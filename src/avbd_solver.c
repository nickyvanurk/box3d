// SPDX-FileCopyrightText: 2026 Nick van Urk
// SPDX-License-Identifier: MIT

// Augmented Vertex Block Descent. Giles, Diaz, Yuksel, SIGGRAPH 2025.
//
// The default solver visits constraints and moves two bodies a little at a time. This one visits bodies. Each
// body solves a 6x6 system over every joint and contact touching it, holding its neighbors still, so a light
// link between a heavy hull and the ground lands on the answer for all of its constraints at once. After each
// sweep the constraint impulses take up what the penalties left over, so joints and contacts end up hard
// rather than springy.
//
// This is the method written for Box3D's substep loop:
// - The unknown is the substep velocity rather than the position. With x = x0 + h * v the two are the same
//   problem, and the multipliers come out as substep impulses, which is what joints and manifolds store.
// - Penalties are measured in units of the row's effective mass, so tuning does not depend on mass or time step.
// - Constraints are linearized at the start of the substep. The curvature of a rotating anchor is added back to
//   second order.
//
// It runs on one thread. The result does not depend on the worker count.
//
// Most of what makes it fast is work it does not repeat. Within a substep a matrix changes only where a limit switches
// on or off, so a factorization is kept and only the branches that changed are done again. A constraint is evaluated
// once per velocity. Rows are packed four wide. None of this changes a bit of the result, and it should stay that way:
// the order of every sum is the order of the plain method.

#include "avbd_solver.h"

#include "body.h"
#include "constraint_graph.h"
#include "contact.h"
#include "contact_solver.h"
#include "core.h"
#include "ctz.h"
#include "joint.h"
#include "math_internal.h"
#include "physics_world.h"
#include "platform.h"
#include "simd.h"
#include "solver_set.h"

#include <float.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define B3_AVBD_MAX_JOINT_ROWS 16
#define B3_AVBD_MAX_CONTACT_ROWS ( B3_MAX_MANIFOLD_POINTS + 6 )
#define B3_AVBD_WIDE_COUNT( rowCount ) ( ( ( rowCount ) + 3 ) >> 2 )

// Iterations per substep, and more of them after the positions have moved
#define B3_AVBD_ITERATIONS 2
#define B3_AVBD_RELAX_ITERATIONS 1

// Penalties in units of the row's effective mass, and the share of the remaining error a multiplier takes up per
// iteration. High and slow is stable for a chain of light links under a heavy load. The other way round is not: error
// that the penalty leaves in the weak directions builds up in the multiplier faster than positions can answer.
#define B3_AVBD_JOINT_PENALTY 1000.0f
#define B3_AVBD_JOINT_DUAL_RATE 0.02f

// Fastest a joint closes its error, in m/s or rad/s. A body moved far from its joint is pulled back, not shot back.
#define B3_AVBD_MAX_JOINT_PUSH 50.0f

// Contacts solved exactly with their group
#define B3_AVBD_CONTACT_PENALTY 30.0f
#define B3_AVBD_CONTACT_DUAL_RATE 0.3f

// Contacts that are swept
#define B3_AVBD_SWEPT_PENALTY 10.0f
#define B3_AVBD_SWEPT_DUAL_RATE 0.1f

// Contact multipliers fade by this much per substep. The points of a face share load in ways that do not change the
// motion, and without this that share wanders and a pile never comes to rest.
#define B3_AVBD_CONTACT_FADE 0.005f

// Steps allowed per iteration to find out which limits are active, and how well the impulses must add up to stop early
#define B3_AVBD_MAX_LIMIT_STEPS 8
#define B3_AVBD_LIMIT_TOLERANCE 0.05f

typedef enum b3AvbdRowType
{
	// Impulse clamped to [lower, upper]
	b3_avbdBox,
	// This row and the ones after it are one vector clamped to length upper
	b3_avbdBall,
	// Contact normal. Adds to the normal sums that limit the friction rows of the same manifold.
	b3_avbdNormal,
	b3_avbdTwist,
	b3_avbdFriction,
	b3_avbdRolling,
} b3AvbdRowType;

// A row as it is built. The solver iterates on the packed copy, see b3AvbdWide.
typedef struct b3AvbdRow
{
	// The residual is dot(axis, vB - vA) + dot(angularB, wB) - dot(angularA, wA) + bias
	// Each vector is loaded four wide together with the number after it.
	b3Vec3 axis;
	float bias;
	b3Vec3 angularA;

	// The bias once positions have moved: without the error correction, which must not stay in the velocity
	float relaxBias;
	b3Vec3 angularB;

	// Multiplier. Stays zero for springs, which have a finite penalty and nothing left to take up.
	float lambda;

	// The penalty is mass * stiffness / compliance
	float stiffness;
	float compliance;
	float lower, upper;
	float leverArm;
	float step;

	// Where the impulse is kept between steps
	float* store;

	uint8_t type;
	uint8_t span;
	bool soft;

	// Largest impulse a bounce may have, zero for every other row
	float cap;
} b3AvbdRow;

// Four rows of one constraint. Unused lanes are zero.
typedef struct b3AvbdWide
{
	float axisX[4], axisY[4], axisZ[4];
	float angularAX[4], angularAY[4], angularAZ[4];
	float angularBX[4], angularBY[4], angularBZ[4];
	float bias[4];
	float lambda[4];
	float penalty[4];

	// Limits of the impulse. Only for rows that are limited on their own, see b3AvbdConstraint::ballMask.
	float lower[4], upper[4];

	// Lever arm of a contact normal, or the radius of a ball
	float reach[4];

	// Stiffness in the factored matrix of a body that is solved on its own, for side A and B
	float sideStiffness[2][4];

	// Residual at the current velocities, see b3AvbdConstraint::fresh
	float residual[4];

	// Impulse applied in the latest evaluation
	float impulse[4];

	// What the latest primal step assumed: an impulse, and how it answers to a change of the residual
	float stepResidual[4];
	float stepImpulse[4];
	float stepStiffness[4];

	// Share of the remaining error the multiplier takes up, zero for springs
	float step[4];
	float relaxBias[4];
	float mass[4];

	uint8_t type[4];
	uint8_t span[4];
} b3AvbdWide;

typedef struct b3AvbdConstraint
{
	int indexA;
	int indexB;
	int rowStart;
	int rowCount;
	int wideStart;

	// Rows that are contact normals
	uint32_t normalMask;

	// First row of every span that is limited by its length
	uint32_t ballMask;

	// Some row has a limit
	bool limited;

	// The body on this side can turn
	bool rotates[2];
	float friction;
	float rollingResistance;

	// One of these is set
	b3JointSim* joint;
	b3ContactConstraint* contact;
	b3ManifoldConstraint* manifold;

	// Some row was at a limit in the latest primal step
	bool clamped;

	// Everything free it touches is solved in one place, so its velocities stay put between a solve and the next
	bool owned;

	// The packed residuals are for the current velocities and biases
	bool fresh;

	// And so are the packed impulses, for the current multipliers
	bool evaluated;

	// Load that limits friction, carried from step to step, with the latest miss and correction rate
	float normalLoad;
	float twistLoad;
	float loadMiss;
	float loadRate;
} b3AvbdConstraint;

typedef struct b3AvbdBody
{
	// Velocity this body would have without constraints
	b3Vec3 linearTarget;
	b3Vec3 angularTarget;

	// Velocity before external forces
	b3Vec3 linearStart;
	b3Vec3 angularStart;
	b3Matrix3 inertia;
	float mass;
	int refStart;
	int refCount;

	// Jointed group, or B3_NULL_INDEX for a body on its own
	int group;
	bool rotates;

	// Part of an island too large to solve exactly
	bool swept;

	// The kept factorization belongs to the current jacobians
	bool factored;
} b3AvbdBody;

// 6x6, padded so that the linear and angular parts are four wide each. Column i of a part is lane B3_LANE( i ).
typedef float b3Matrix6[6][8];
#define B3_LANE( i ) ( ( i ) + ( ( i ) > 2 ? 1 : 0 ) )

// Kept factorization of a body that is solved on its own
typedef struct b3BodyFactor
{
	b3Matrix6 block;
	float inverse[8];
} b3BodyFactor;

// Bodies held together by joints. Solving their shared rigid motion as one more block is what lets a machine
// carry its weight in a couple of sweeps, and it keeps the momentum of a machine in free flight exact.
typedef struct b3AvbdGroup
{
	// Center of mass, relative to the first body
	b3Vec3 center;
	float mass;
	int bodyStart, bodyCount;
	int refStart, refCount;
	bool rotates;

	// Nothing free outside the group touches it
	bool isolated;

	// Sparse factorization over the group, or NULL when the group is too large and its bodies are swept instead
	struct b3GroupFactor* factor;
} b3AvbdGroup;

// Elimination plan for the system of one group. Nodes are numbered in elimination order. A tree of joints creates
// no fill, so the cost is linear in the number of bodies.
typedef struct b3GroupFactor
{
	int byteCount;
	int nodeCount;
	int blockCount;

	// Body index of each node
	int* bodies;

	// Off diagonal blocks of node i are columnStart[i] to columnStart[i + 1], rows ascending
	int* columnStart;
	int* rows;

	// Where each pair of blocks in a column lands when the node is eliminated. Blocks below nodeCount are diagonal.
	int* targetStart;
	int* targets;

	// Constraints touching the group
	int constraintCount;
	int* constraints;

	// For each constraint: node of A, node of B, off diagonal block
	int* slots;

	// Diagonal blocks, one per node. Only the lower triangle is valid and each row of the block holds one of its
	// columns.
	b3Matrix6* diagonals;
	float ( *inverses )[8];

	// Off diagonal blocks by row, by column, and by column with the diagonal divided out
	b3Matrix6* blocks;
	b3Matrix6* transposes;
	b3Matrix6* solved;

	// What each pair of blocks takes from its target, or NULL when there are too many to be worth keeping
	b3Matrix6* updates;

	float ( *rhs )[8];

	// Nodes whose column must be put together and eliminated again
	bool* dirty;
} b3GroupFactor;

typedef struct b3AvbdPart
{
	int bodyStart, bodyCount;
	int constraintStart, constraintCount;
	int groupStart, groupCount;
	int guestStart, guestCount;

	// Where the part lays out the rows of its joints, with room for as many as they can have
	int jointRowStart, jointWideStart;
} b3AvbdPart;

struct b3AvbdSolver
{
	void* memory;

	b3ContactConstraint* contacts;
	b3ManifoldConstraint* manifolds;
	b3ContactSpec* specs;
	int contactCount;
	int manifoldCount;

	b3JointSim** joints;
	int jointCount;

	// Joint types that keep their own sequential impulse solver
	b3JointSim** guestJoints;
	int guestCount;

	b3AvbdConstraint* constraints;
	int constraintCount;
	b3AvbdRow* rows;
	b3AvbdWide* wides;

	// The rows of joints follow those of contacts. Each part lays out its own again every substep.
	int jointRowStart;
	int jointWideStart;

	b3AvbdBody* bodies;
	b3BodyFactor* bodyFactors;
	int bodyCount;

	// constraint index * 2 + (1 if the body is body B)
	int* refs;

	b3AvbdGroup* groups;
	int groupCount;
	int* groupBodies;
	int groupBodyCount;
	int groupRefCount;

	// Constraints that reach outside the group, same encoding as refs
	int* groupRefs;

	// Body centers relative to the group center
	b3Vec3* arms;

	// Parts, for solving on several threads. A part is a union of islands: bodies tied by constraints or guest joints
	// share one, and nothing a part reads or writes is written by another, so the parts can be solved in any order or
	// at once and every body sees the same numbers it would in one serial pass. Their lists keep index order, which is
	// the serial order within each island. One part holds everything when there is one worker.
	b3AvbdPart* parts;
	int partCount;
	int* partBodies;
	int* partConstraints;
	int* partGroups;
	int* partGuests;
	void* partMemory;
	int partByteCount;
};

static bool b3IsZeroMatrix( b3Matrix3 m )
{
	return b3Dot( m.cx, m.cx ) + b3Dot( m.cy, m.cy ) + b3Dot( m.cz, m.cz ) == 0.0f;
}

static bool b3IsGuestJoint( b3JointType type )
{
	return type == b3_moverJoint || type == b3_pogoJoint || type == b3_tireJoint;
}

static int b3AvbdAlign( int size )
{
	return ( size + 63 ) & ~63;
}

b3AvbdSolver* b3CreateAvbdSolver( b3World* world, b3StepContext* context )
{
	b3GraphColor* colors = world->constraintGraph.colors;

	int contactCount = 0;
	int manifoldCount = 0;
	int jointCount = 0;
	for ( int i = 0; i < B3_GRAPH_COLOR_COUNT; ++i )
	{
		contactCount += colors[i].convexContacts.count + colors[i].contacts.count;
		jointCount += colors[i].jointSims.count;
		for ( int j = 0; j < colors[i].convexContacts.count; ++j )
		{
			b3Contact* contact = b3Array_Get( world->contacts, colors[i].convexContacts.data[j] );
			manifoldCount += contact->manifoldCount;
		}
		for ( int j = 0; j < colors[i].contacts.count; ++j )
		{
			manifoldCount += colors[i].contacts.data[j].manifoldCount;
		}
	}

	int bodyCount = context->awakeBodyCount;
	int constraintCapacity = manifoldCount + jointCount;
	int rowCapacity = manifoldCount * B3_AVBD_MAX_CONTACT_ROWS + jointCount * B3_AVBD_MAX_JOINT_ROWS;
	int wideCapacity = manifoldCount * B3_AVBD_WIDE_COUNT( B3_AVBD_MAX_CONTACT_ROWS ) +
					   jointCount * B3_AVBD_WIDE_COUNT( B3_AVBD_MAX_JOINT_ROWS );

	int sizes[] = {
		b3AvbdAlign( sizeof( b3AvbdSolver ) ),
		b3AvbdAlign( contactCount * sizeof( b3ContactConstraint ) ),
		b3AvbdAlign( manifoldCount * sizeof( b3ManifoldConstraint ) ),
		b3AvbdAlign( contactCount * sizeof( b3ContactSpec ) ),
		b3AvbdAlign( jointCount * sizeof( b3JointSim* ) ),
		b3AvbdAlign( jointCount * sizeof( b3JointSim* ) ),
		b3AvbdAlign( constraintCapacity * sizeof( b3AvbdConstraint ) ),
		b3AvbdAlign( rowCapacity * sizeof( b3AvbdRow ) ),
		b3AvbdAlign( bodyCount * sizeof( b3AvbdBody ) ),
		b3AvbdAlign( 2 * constraintCapacity * sizeof( int ) ),
		b3AvbdAlign( ( bodyCount / 2 + 1 ) * sizeof( b3AvbdGroup ) ),
		b3AvbdAlign( bodyCount * sizeof( int ) ),
		b3AvbdAlign( 2 * constraintCapacity * sizeof( int ) ),
		b3AvbdAlign( bodyCount * sizeof( b3Vec3 ) ),
		b3AvbdAlign( wideCapacity * sizeof( b3AvbdWide ) ),
		b3AvbdAlign( bodyCount * sizeof( b3BodyFactor ) ),
	};

	int total = 0;
	for ( int i = 0; i < (int)( sizeof( sizes ) / sizeof( sizes[0] ) ); ++i )
	{
		total += sizes[i];
	}

	char* memory = b3StackAlloc( &world->stack, total, "avbd" );
	b3AvbdSolver* solver = (b3AvbdSolver*)memory;
	*solver = (b3AvbdSolver){ 0 };
	solver->memory = memory;

	char* cursor = memory + sizes[0];
	solver->contacts = (b3ContactConstraint*)cursor;
	cursor += sizes[1];
	solver->manifolds = (b3ManifoldConstraint*)cursor;
	cursor += sizes[2];
	solver->specs = (b3ContactSpec*)cursor;
	cursor += sizes[3];
	solver->joints = (b3JointSim**)cursor;
	cursor += sizes[4];
	solver->guestJoints = (b3JointSim**)cursor;
	cursor += sizes[5];
	solver->constraints = (b3AvbdConstraint*)cursor;
	cursor += sizes[6];
	solver->rows = (b3AvbdRow*)cursor;
	cursor += sizes[7];
	solver->bodies = (b3AvbdBody*)cursor;
	cursor += sizes[8];
	solver->refs = (int*)cursor;
	cursor += sizes[9];
	solver->groups = (b3AvbdGroup*)cursor;
	cursor += sizes[10];
	solver->groupBodies = (int*)cursor;
	cursor += sizes[11];
	solver->groupRefs = (int*)cursor;
	cursor += sizes[12];
	solver->arms = (b3Vec3*)cursor;
	cursor += sizes[13];
	solver->wides = (b3AvbdWide*)cursor;
	cursor += sizes[14];
	solver->bodyFactors = (b3BodyFactor*)cursor;

	solver->bodyCount = bodyCount;

	int manifoldStart = 0;
	for ( int i = 0; i < B3_GRAPH_COLOR_COUNT; ++i )
	{
		for ( int j = 0; j < colors[i].convexContacts.count; ++j )
		{
			int contactId = colors[i].convexContacts.data[j];
			int count = b3Array_Get( world->contacts, contactId )->manifoldCount;
			solver->specs[solver->contactCount++] = (b3ContactSpec){
				.contactId = contactId,
				.manifoldStart = manifoldStart,
				.manifoldCount = (uint16_t)count,
			};
			manifoldStart += count;
		}
		for ( int j = 0; j < colors[i].contacts.count; ++j )
		{
			b3ContactSpec spec = colors[i].contacts.data[j];
			spec.manifoldStart = manifoldStart;
			manifoldStart += spec.manifoldCount;
			solver->specs[solver->contactCount++] = spec;
		}
		for ( int j = 0; j < colors[i].jointSims.count; ++j )
		{
			b3JointSim* joint = colors[i].jointSims.data + j;
			if ( joint->type == b3_filterJoint )
			{
				continue;
			}
			if ( b3IsGuestJoint( joint->type ) )
			{
				solver->guestJoints[solver->guestCount++] = joint;
			}
			else
			{
				solver->joints[solver->jointCount++] = joint;
			}
		}
	}
	solver->manifoldCount = manifoldStart;

	return solver;
}

void b3DestroyAvbdSolver( b3World* world, b3AvbdSolver* solver )
{
	b3StackFree( &world->stack, solver->memory );
}

static void b3GetJointBodies( b3JointSim* joint, int* indexA, int* indexB )
{
#define B3_JOINT_BODIES( MEMBER )                                                                                      \
	*indexA = joint->MEMBER.indexA;                                                                                    \
	*indexB = joint->MEMBER.indexB;                                                                                    \
	break

	switch ( joint->type )
	{
		case b3_parallelJoint:
			B3_JOINT_BODIES( parallelJoint );
		case b3_distanceJoint:
			B3_JOINT_BODIES( distanceJoint );
		case b3_motorJoint:
			B3_JOINT_BODIES( motorJoint );
		case b3_prismaticJoint:
			B3_JOINT_BODIES( prismaticJoint );
		case b3_revoluteJoint:
			B3_JOINT_BODIES( revoluteJoint );
		case b3_sphericalJoint:
			B3_JOINT_BODIES( sphericalJoint );
		case b3_weldJoint:
			B3_JOINT_BODIES( weldJoint );
		case b3_wheelJoint:
			B3_JOINT_BODIES( wheelJoint );
		case b3_motionLockJoint:
			B3_JOINT_BODIES( motionLockJoint );
		case b3_moverJoint:
			B3_JOINT_BODIES( moverJoint );
		case b3_pogoJoint:
			B3_JOINT_BODIES( pogoJoint );
		case b3_tireJoint:
			B3_JOINT_BODIES( tireJoint );
		default:
			B3_ASSERT( false );
			*indexA = B3_NULL_INDEX;
			*indexB = B3_NULL_INDEX;
	}

#undef B3_JOINT_BODIES
}

//--------------------------------------------------------------------------------------------------
// Joint rows
//--------------------------------------------------------------------------------------------------

// Everything needed to turn a joint into rows
typedef struct b3RowBuilder
{
	b3StepContext* context;
	b3JointSim* base;
	b3BodyState* stateA;
	b3BodyState* stateB;
	b3AvbdRow* rows;
	int count;

	// Anchors relative to the body centers. The anchor on A includes the joint separation.
	b3Vec3 rA, rB;

	// How far the anchors curve away from a straight line this substep, as a velocity
	b3Vec3 curve;
} b3RowBuilder;

static b3AvbdRow* b3PushRow( b3RowBuilder* b, b3Vec3 axis, b3Vec3 angularA, b3Vec3 angularB, float bias, float* store )
{
	B3_ASSERT( b->count < B3_AVBD_MAX_JOINT_ROWS );
	b3AvbdRow* row = b->rows + b->count;
	b->count += 1;

	*row = (b3AvbdRow){
		.axis = axis,
		.angularA = angularA,
		.angularB = angularB,
		.bias = bias,
		.relaxBias = bias,
		.lambda = *store,
		.stiffness = B3_AVBD_JOINT_PENALTY,
		.compliance = 1.0f,
		.step = B3_AVBD_JOINT_DUAL_RATE,
		.lower = -FLT_MAX,
		.upper = FLT_MAX,
		.store = store,
		.type = b3_avbdBox,
		.span = 1,
	};
	return row;
}

static b3AvbdRow* b3PushLinearRow( b3RowBuilder* b, b3Vec3 axis, float bias, float* store )
{
	return b3PushRow( b, axis, b3Cross( b->rA, axis ), b3Cross( b->rB, axis ), bias, store );
}

static b3AvbdRow* b3PushAngularRow( b3RowBuilder* b, b3Vec3 axis, float bias, float* store )
{
	return b3PushRow( b, b3Vec3_zero, axis, axis, bias, store );
}

// A spring is a finite penalty with no multiplier. This is the implicit Euler spring b3MakeSoft encodes.
static void b3SoftenRow( b3AvbdRow* row, b3Softness softness, float c )
{
	row->soft = true;
	row->lambda = 0.0f;
	row->bias = softness.biasRate * c;
	row->relaxBias = row->bias;
	bool springs = softness.impulseScale > 0.0f;
	row->stiffness = springs ? softness.massScale : 0.0f;
	row->compliance = springs ? softness.impulseScale : 1.0f;
}

static void b3MakeBall( b3AvbdRow* row, int span, float radius )
{
	row->type = b3_avbdBall;
	row->span = (uint8_t)span;
	row->upper = radius;
}

static float b3Hard( const b3RowBuilder* b, float c )
{
	return b3ClampFloat( b->base->constraintSoftness.biasRate * c, -B3_AVBD_MAX_JOINT_PUSH, B3_AVBD_MAX_JOINT_PUSH );
}

// One sided limit. The error c is negative when violated.
static float b3LimitBias( const b3RowBuilder* b, float c )
{
	return c > 0.0f ? b3RigidLinearBias( c, b->context ) : b3Hard( b, c );
}

static const b3Vec3 b3_worldAxes[3] = { { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } };

static void b3PushPoint( b3RowBuilder* b, b3Vec3 separation, b3Vec3* store )
{
	b3Vec3 push = b3MulSV( b->base->constraintSoftness.biasRate, separation );
	float speed = b3Length( push );
	if ( speed > B3_AVBD_MAX_JOINT_PUSH )
	{
		push = b3MulSV( B3_AVBD_MAX_JOINT_PUSH / speed, push );
	}
	b3Vec3 bias = b3Add( b->curve, push );
	float* stores = &store->x;
	const float* biases = &bias.x;
	for ( int i = 0; i < 3; ++i )
	{
		b3PushLinearRow( b, b3_worldAxes[i], biases[i], stores + i )->relaxBias = 0.0f;
	}
}

static void b3PushRotationLock( b3RowBuilder* b, b3Vec3 error, b3Vec3* store )
{
	float* stores = &store->x;
	const float* errors = &error.x;
	for ( int i = 0; i < 3; ++i )
	{
		b3PushAngularRow( b, b3_worldAxes[i], b3Hard( b, errors[i] ), stores + i )->relaxBias = 0.0f;
	}
}

static void b3PushAxisLock( b3RowBuilder* b, b3Quat quatA, b3Quat relQ, b3Vec2* store )
{
	b3Vec3 perpX = b3MulSV(
		0.5f, b3RotateVector( quatA, b3Add( b3MulSV( relQ.s, b3Vec3_axisX ), b3Cross( relQ.v, b3Vec3_axisX ) ) ) );
	b3Vec3 perpY = b3MulSV(
		0.5f, b3RotateVector( quatA, b3Add( b3MulSV( relQ.s, b3Vec3_axisY ), b3Cross( relQ.v, b3Vec3_axisY ) ) ) );
	b3PushAngularRow( b, perpX, b3Hard( b, relQ.v.x ), &store->x )->relaxBias = 0.0f;
	b3PushAngularRow( b, perpY, b3Hard( b, relQ.v.y ), &store->y )->relaxBias = 0.0f;
}

static void b3PushLimit( b3RowBuilder* b, b3Vec3 axis, bool linear, float lower, float upper, float value,
						 float* lowerStore, float* upperStore )
{
	b3AvbdRow* row;
	float c = value - lower;
	float bias = b3LimitBias( b, c );
	row = linear ? b3PushLinearRow( b, axis, bias, lowerStore ) : b3PushAngularRow( b, axis, bias, lowerStore );
	row->lower = 0.0f;
	row->relaxBias = b3MaxFloat( bias, 0.0f );

	c = upper - value;
	bias = b3LimitBias( b, c );
	axis = b3Neg( axis );
	row = linear ? b3PushLinearRow( b, axis, bias, upperStore ) : b3PushAngularRow( b, axis, bias, upperStore );
	row->lower = 0.0f;
	row->relaxBias = b3MaxFloat( bias, 0.0f );
}

static void b3PushMotor( b3RowBuilder* b, b3Vec3 axis, bool linear, float speed, float maxForce, float* store )
{
	b3AvbdRow* row = linear ? b3PushLinearRow( b, axis, -speed, store ) : b3PushAngularRow( b, axis, -speed, store );
	row->upper = b->context->h * maxForce;
	row->lower = -row->upper;
}

// Rotation error between the joint frames as a world vector. Zero when relQ equals the target.
static b3Vec3 b3GetRotationError( b3Quat quatA, b3Quat relQ, b3Quat target )
{
	return b3Neg( b3RotateVector( quatA, b3DeltaQuatToRotation( relQ, target ) ) );
}

static void b3SetAnchors( b3RowBuilder* b, b3Vec3 rA, b3Vec3 rB )
{
	b->rA = rA;
	b->rB = rB;
	b3Vec3 wA = b->stateA->angularVelocity;
	b3Vec3 wB = b->stateB->angularVelocity;
	b3Vec3 curveA = b3Cross( wA, b3Cross( wA, rA ) );
	b3Vec3 curveB = b3Cross( wB, b3Cross( wB, rB ) );

	// An arc never leaves its circle, however large the turn. The series alone grows without bound.
	float quarter = 0.25f * b->context->h * b->context->h;
	curveA = b3MulSV( 1.0f / ( 1.0f + quarter * b3Dot( wA, wA ) ), curveA );
	curveB = b3MulSV( 1.0f / ( 1.0f + quarter * b3Dot( wB, wB ) ), curveB );
	b->curve = b3MulSV( 0.5f * b->context->h, b3Sub( curveB, curveA ) );
}

static int b3BuildJointRows( b3StepContext* context, b3JointSim* base, b3BodyState* stateA, b3BodyState* stateB,
							 b3AvbdRow* rows )
{
	b3RowBuilder builder = { .context = context, .base = base, .stateA = stateA, .stateB = stateB, .rows = rows };
	b3RowBuilder* b = &builder;

	b3Quat dqA = stateA->deltaRotation;
	b3Quat dqB = stateB->deltaRotation;
	b3Vec3 dp = b3Sub( stateB->deltaPosition, stateA->deltaPosition );
	bool rotates = base->fixedRotation == false;
	float h = context->h;

	switch ( base->type )
	{
		case b3_revoluteJoint:
		{
			b3RevoluteJoint* joint = &base->revoluteJoint;
			b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
			b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
			if ( b3DotQuat( quatA, quatB ) < 0.0f )
			{
				quatB = b3NegateQuat( quatB );
			}
			b3Quat relQ = b3InvMulQuat( quatA, quatB );
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3SetAnchors( b, rA, rB );
			b3PushPoint( b, b3Add( b3Add( dp, b3Sub( rB, rA ) ), joint->deltaCenter ), &joint->linearImpulse );

			if ( rotates )
			{
				b3PushAxisLock( b, quatA, relQ, &joint->perpImpulse );

				b3Vec3 axis = b3RotateVector( quatA, b3Vec3_axisZ );
				joint->rotationAxisZ = axis;
				float angle = b3GetTwistAngle( relQ );
				if ( joint->enableSpring )
				{
					b3AvbdRow* row = b3PushAngularRow( b, axis, 0.0f, &joint->springImpulse );
					b3SoftenRow( row, joint->springSoftness, b3UnwindAngle( angle - joint->targetAngle ) );
					row->upper = h * joint->maxSpringTorque;
					row->lower = -row->upper;
				}
				if ( joint->enableMotor )
				{
					b3PushMotor( b, axis, false, joint->motorSpeed, joint->maxMotorTorque, &joint->motorImpulse );
				}
				if ( joint->enableLimit )
				{
					b3PushLimit( b, axis, false, joint->lowerAngle, joint->upperAngle, angle, &joint->lowerImpulse,
								 &joint->upperImpulse );
				}
			}
		}
		break;

		case b3_prismaticJoint:
		{
			b3PrismaticJoint* joint = &base->prismaticJoint;
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3Vec3 d = b3Add( b3Add( dp, joint->deltaCenter ), b3Sub( rB, rA ) );
			b3SetAnchors( b, b3Add( rA, d ), rB );

			b3Vec3 axis = b3RotateVector( dqA, joint->jointAxis );
			b3Vec3 perpY = b3RotateVector( dqA, joint->perpAxisY );
			b3Vec3 perpZ = b3RotateVector( dqA, joint->perpAxisZ );
			b3PushLinearRow( b, perpY, b3Hard( b, b3Dot( perpY, d ) ) + b3Dot( perpY, b->curve ),
							 &joint->perpImpulse.x )
				->relaxBias = 0.0f;
			b3PushLinearRow( b, perpZ, b3Hard( b, b3Dot( perpZ, d ) ) + b3Dot( perpZ, b->curve ),
							 &joint->perpImpulse.y )
				->relaxBias = 0.0f;

			if ( rotates )
			{
				b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
				b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
				b3Quat relQ = b3InvMulQuat( quatA, quatB );
				b3PushRotationLock( b, b3GetRotationError( quatA, relQ, b3Quat_identity ), &joint->angularImpulse );
			}

			float translation = b3Dot( d, axis );
			if ( joint->enableSpring )
			{
				b3AvbdRow* row = b3PushLinearRow( b, axis, 0.0f, &joint->springImpulse );
				b3SoftenRow( row, joint->springSoftness, translation - joint->targetTranslation );
			}
			if ( joint->enableMotor )
			{
				float speed = joint->motorSpeed;
				if ( joint->enableLimit )
				{
					// A motor must not drive through its own limit
					speed = b3ClampFloat( speed, ( joint->lowerTranslation - translation ) * context->inv_h,
										  ( joint->upperTranslation - translation ) * context->inv_h );
				}
				b3PushMotor( b, axis, true, speed, joint->maxMotorForce, &joint->motorImpulse );
			}
			if ( joint->enableLimit )
			{
				b3PushLimit( b, axis, true, joint->lowerTranslation, joint->upperTranslation, translation,
							 &joint->lowerImpulse, &joint->upperImpulse );
			}
		}
		break;

		case b3_weldJoint:
		{
			b3WeldJoint* joint = &base->weldJoint;
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3SetAnchors( b, rA, rB );
			b3Vec3 separation = b3Add( b3Add( dp, b3Sub( rB, rA ) ), joint->deltaCenter );
			b3PushPoint( b, separation, &joint->linearImpulse );
			if ( joint->linearHertz > 0.0f )
			{
				for ( int i = 0; i < 3; ++i )
				{
					b3SoftenRow( rows + i, joint->linearSpring, ( &separation.x )[i] );
				}
			}

			if ( rotates )
			{
				b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
				b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
				if ( b3DotQuat( quatA, quatB ) < 0.0f )
				{
					quatB = b3NegateQuat( quatB );
				}
				b3Vec3 error = b3GetRotationError( quatA, b3InvMulQuat( quatA, quatB ), b3Quat_identity );
				b3PushRotationLock( b, error, &joint->angularImpulse );
				if ( joint->angularHertz > 0.0f )
				{
					for ( int i = 0; i < 3; ++i )
					{
						b3SoftenRow( rows + 3 + i, joint->angularSpring, ( &error.x )[i] );
					}
				}
			}
		}
		break;

		case b3_sphericalJoint:
		{
			b3SphericalJoint* joint = &base->sphericalJoint;
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3SetAnchors( b, rA, rB );
			b3PushPoint( b, b3Add( b3Add( dp, b3Sub( rB, rA ) ), joint->deltaCenter ), &joint->linearImpulse );

			if ( rotates == false )
			{
				break;
			}

			b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
			b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
			b3Quat relQ = b3InvMulQuat( quatA, quatB );

			if ( joint->enableSpring )
			{
				b3Vec3 error = b3GetRotationError( quatA, relQ, joint->targetRotation );
				for ( int i = 0; i < 3; ++i )
				{
					b3AvbdRow* row = b3PushAngularRow( b, b3_worldAxes[i], 0.0f, &joint->springImpulse.x + i );
					b3SoftenRow( row, joint->springSoftness, ( &error.x )[i] );
				}
			}
			if ( joint->enableMotor )
			{
				b3Vec3 velocity = b3RotateVector( quatA, joint->motorVelocity );
				b3AvbdRow* first = rows + b->count;
				for ( int i = 0; i < 3; ++i )
				{
					b3PushAngularRow( b, b3_worldAxes[i], -( &velocity.x )[i], &joint->motorImpulse.x + i );
				}
				b3MakeBall( first, 3, h * joint->maxMotorTorque );
			}
			if ( joint->enableTwistLimit || joint->enableConeLimit )
			{
				b3Vec3 coneAxis = b3RotateVector( quatA, b3Vec3_axisZ );
				b3Vec3 twistAxis = b3RotateVector( quatB, b3Vec3_axisZ );
				b3Vec3 swingAxis = b3Normalize( b3Cross( coneAxis, twistAxis ) );
				if ( joint->enableTwistLimit )
				{
					float tanHalf = sqrtf( ( relQ.v.x * relQ.v.x + relQ.v.y * relQ.v.y ) /
										   b3MaxFloat( relQ.v.z * relQ.v.z + relQ.s * relQ.s, FLT_EPSILON ) );
					b3Vec3 jacobian = b3MulAdd( coneAxis, tanHalf, b3Cross( swingAxis, coneAxis ) );
					joint->twistJacobian = jacobian;
					b3PushLimit( b, jacobian, false, joint->lowerTwistAngle, joint->upperTwistAngle,
								 b3GetTwistAngle( relQ ), &joint->lowerTwistImpulse, &joint->upperTwistImpulse );
				}
				if ( joint->enableConeLimit )
				{
					joint->swingAxis = swingAxis;
					b3AvbdRow* row = b3PushAngularRow( b, b3Neg( swingAxis ),
													   b3LimitBias( b, joint->coneAngle - b3GetSwingAngle( relQ ) ),
													   &joint->swingImpulse );
					row->lower = 0.0f;
					row->relaxBias = b3MaxFloat( row->bias, 0.0f );
				}
			}
		}
		break;

		case b3_distanceJoint:
		{
			b3DistanceJoint* joint = &base->distanceJoint;
			b3Vec3 rA = b3RotateVector( dqA, joint->anchorA );
			b3Vec3 rB = b3RotateVector( dqB, joint->anchorB );
			b3SetAnchors( b, rA, rB );
			b3Vec3 d = b3Add( joint->deltaCenter, b3Add( dp, b3Sub( rB, rA ) ) );
			float length = b3Length( d );
			b3Vec3 axis = b3Normalize( d );

			if ( joint->enableSpring && ( joint->minLength < joint->maxLength || joint->enableLimit == false ) )
			{
				if ( joint->hertz > 0.0f )
				{
					b3AvbdRow* row = b3PushLinearRow( b, axis, 0.0f, &joint->impulse );
					b3SoftenRow( row, joint->distanceSoftness, length - joint->length );
					row->lower = h * joint->lowerSpringForce;
					row->upper = h * joint->upperSpringForce;
				}
				if ( joint->enableLimit )
				{
					b3PushLimit( b, axis, true, joint->minLength, joint->maxLength, length, &joint->lowerImpulse,
								 &joint->upperImpulse );
				}
				if ( joint->enableMotor )
				{
					b3PushMotor( b, axis, true, joint->motorSpeed, joint->maxMotorForce, &joint->motorImpulse );
				}
			}
			else
			{
				// The rod swings as well as its anchors
				b3Vec3 v = b3Sub( b3Add( stateB->linearVelocity, b3Cross( stateB->angularVelocity, rB ) ),
								  b3Add( stateA->linearVelocity, b3Cross( stateA->angularVelocity, rA ) ) );
				b3Vec3 perp = b3MulSub( v, b3Dot( v, axis ), axis );
				float swing = length > B3_LINEAR_SLOP ? 0.5f * h * b3Dot( perp, perp ) / length : 0.0f;
				b3PushLinearRow( b, axis, b3Hard( b, length - joint->length ) + b3Dot( axis, b->curve ) + swing,
								 &joint->impulse )
					->relaxBias = 0.0f;
			}
		}
		break;

		case b3_motorJoint:
		{
			b3MotorJoint* joint = &base->motorJoint;
			b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
			b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
			if ( b3DotQuat( quatA, quatB ) < 0.0f )
			{
				quatB = b3NegateQuat( quatB );
			}
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3SetAnchors( b, rA, rB );

			if ( rotates && joint->maxSpringTorque > 0.0f && joint->angularHertz > 0.0f )
			{
				b3Vec3 error = b3GetRotationError( quatA, b3InvMulQuat( quatA, quatB ), b3Quat_identity );
				b3AvbdRow* first = rows + b->count;
				for ( int i = 0; i < 3; ++i )
				{
					b3AvbdRow* row = b3PushAngularRow( b, b3_worldAxes[i], 0.0f, &joint->angularSpringImpulse.x + i );
					b3SoftenRow( row, joint->angularSpring, ( &error.x )[i] );
				}
				b3MakeBall( first, 3, h * joint->maxSpringTorque );
			}
			if ( rotates && joint->maxVelocityTorque > 0.0f )
			{
				b3AvbdRow* first = rows + b->count;
				for ( int i = 0; i < 3; ++i )
				{
					b3PushAngularRow( b, b3_worldAxes[i], -( &joint->angularVelocity.x )[i],
									  &joint->angularVelocityImpulse.x + i );
				}
				b3MakeBall( first, 3, h * joint->maxVelocityTorque );
			}
			if ( joint->maxSpringForce > 0.0f && joint->linearHertz > 0.0f )
			{
				b3Vec3 separation = b3Add( b3Add( dp, b3Sub( rB, rA ) ), joint->deltaCenter );
				b3AvbdRow* first = rows + b->count;
				for ( int i = 0; i < 3; ++i )
				{
					b3AvbdRow* row = b3PushLinearRow( b, b3_worldAxes[i], 0.0f, &joint->linearSpringImpulse.x + i );
					b3SoftenRow( row, joint->linearSpring, ( &separation.x )[i] );
				}
				b3MakeBall( first, 3, h * joint->maxSpringForce );
			}
			if ( joint->maxVelocityForce > 0.0f )
			{
				b3AvbdRow* first = rows + b->count;
				for ( int i = 0; i < 3; ++i )
				{
					b3PushLinearRow( b, b3_worldAxes[i], -( &joint->linearVelocity.x )[i],
									 &joint->linearVelocityImpulse.x + i );
				}
				b3MakeBall( first, 3, h * joint->maxVelocityForce );
			}
		}
		break;

		case b3_parallelJoint:
		{
			b3ParallelJoint* joint = &base->parallelJoint;
			if ( rotates == false || joint->maxTorque <= 0.0f )
			{
				break;
			}
			b3Quat quatA = b3MulQuat( dqA, joint->quatA );
			b3Quat quatB = b3MulQuat( dqB, joint->quatB );
			if ( b3DotQuat( quatA, quatB ) < 0.0f )
			{
				quatB = b3NegateQuat( quatB );
			}
			b3Quat relQ = b3InvMulQuat( quatA, quatB );
			b3PushAxisLock( b, quatA, relQ, &joint->perpImpulse );
			joint->perpAxisX = rows[0].angularB;
			joint->perpAxisY = rows[1].angularB;
			b3SoftenRow( rows + 0, joint->softness, relQ.v.x );
			b3SoftenRow( rows + 1, joint->softness, relQ.v.y );
			b3MakeBall( rows, 2, h * joint->maxTorque );
		}
		break;

		case b3_wheelJoint:
		{
			b3WheelJoint* joint = &base->wheelJoint;
			b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
			b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
			if ( b3DotQuat( quatA, quatB ) < 0.0f )
			{
				quatB = b3NegateQuat( quatB );
			}
			b3Quat relQ = b3InvMulQuat( quatA, quatB );
			b3Matrix3 matrixA = b3MakeMatrixFromQuat( quatA );
			b3Matrix3 matrixB = b3MakeMatrixFromQuat( quatB );
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3Vec3 d = b3Add( b3Add( dp, joint->deltaCenter ), b3Sub( rB, rA ) );
			b3SetAnchors( b, b3Add( rA, d ), rB );

			b3PushLinearRow( b, matrixA.cy, b3Hard( b, b3Dot( matrixA.cy, d ) ) + b3Dot( matrixA.cy, b->curve ),
							 &joint->linearImpulse.x )
				->relaxBias = 0.0f;
			b3PushLinearRow( b, matrixA.cz, b3Hard( b, b3Dot( matrixA.cz, d ) ) + b3Dot( matrixA.cz, b->curve ),
							 &joint->linearImpulse.y )
				->relaxBias = 0.0f;

			float translation = b3Dot( matrixA.cx, d );
			if ( joint->enableSuspensionSpring )
			{
				b3AvbdRow* row = b3PushLinearRow( b, matrixA.cx, 0.0f, &joint->suspensionSpringImpulse );
				b3SoftenRow( row, joint->suspensionSoftness, translation );
			}
			if ( joint->enableSuspensionLimit )
			{
				b3PushLimit( b, matrixA.cx, true, joint->lowerSuspensionLimit, joint->upperSuspensionLimit, translation,
							 &joint->lowerSuspensionImpulse, &joint->upperSuspensionImpulse );
			}

			if ( rotates == false )
			{
				break;
			}

			if ( joint->enableSteering )
			{
				float cs = b3Dot( matrixB.cz, matrixA.cz );
				float ss = -b3Dot( matrixB.cz, matrixA.cy );
				float den = cs * cs + ss * ss;
				den = den > 0.0f ? 1.0f / den : 0.0f;
				b3Vec3 steeringAxis = b3MulSV(
					den, b3Cross( matrixB.cz, b3Sub( b3MulSV( -cs, matrixA.cy ), b3MulSV( ss, matrixA.cz ) ) ) );
				float angle = b3Atan2( ss, cs );

				b3AvbdRow* row = b3PushAngularRow( b, steeringAxis, 0.0f, &joint->steeringSpringImpulse );
				b3SoftenRow( row, joint->steeringSoftness, b3UnwindAngle( angle - joint->targetSteeringAngle ) );
				row->upper = h * joint->maxSteeringTorque;
				row->lower = -row->upper;

				if ( joint->enableSteeringLimit )
				{
					b3PushLimit( b, steeringAxis, false, joint->lowerSteeringLimit, joint->upperSteeringLimit, angle,
								 &joint->lowerSteeringImpulse, &joint->upperSteeringImpulse );
				}

				b3Vec3 u = b3Cross( matrixB.cz, matrixA.cx );
				float length = b3Length( u );
				if ( length > B3_MIN_CONSTRAINT_AXIS )
				{
					b3PushAngularRow( b, b3MulSV( 1.0f / length, u ), b3Hard( b, b3Dot( matrixA.cx, matrixB.cz ) ),
									  &joint->angularImpulse.x )
						->relaxBias = 0.0f;
				}
			}
			else
			{
				b3PushAxisLock( b, quatA, relQ, &joint->angularImpulse );
			}

			if ( joint->enableSpinMotor )
			{
				b3PushMotor( b, matrixB.cz, false, joint->spinSpeed, joint->maxSpinTorque, &joint->spinImpulse );
			}
		}
		break;

		case b3_motionLockJoint:
		{
			b3MotionLockJoint* joint = &base->motionLockJoint;
			b3Quat quatA = b3MulQuat( dqA, joint->frameA.q );
			b3Vec3 rA = b3RotateVector( dqA, joint->frameA.p );
			b3Vec3 rB = b3RotateVector( dqB, joint->frameB.p );
			b3Vec3 dpA = b3Add( stateA->deltaPosition, b3Sub( rA, joint->frameA.p ) );
			b3Vec3 dpB = b3Add( stateB->deltaPosition, b3Sub( rB, joint->frameB.p ) );
			b3Vec3 d = b3Add( joint->separation, b3Sub( dpB, dpA ) );
			b3SetAnchors( b, b3Add( rA, d ), rB );

			b3Matrix3 frame = b3MakeMatrixFromQuat( quatA );
			const b3Vec3 axes[3] = { frame.cx, frame.cy, frame.cz };
			for ( int i = 0; i < 3; ++i )
			{
				if ( joint->lockLinear[i] )
				{
					b3PushLinearRow( b, axes[i], b3Hard( b, b3Dot( axes[i], d ) ) + b3Dot( axes[i], b->curve ),
									 &joint->linearImpulse.x + i )
						->relaxBias = 0.0f;
				}
			}
			if ( joint->lockRotationXY && rotates )
			{
				b3Quat quatB = b3MulQuat( dqB, joint->frameB.q );
				if ( b3DotQuat( quatA, quatB ) < 0.0f )
				{
					quatB = b3NegateQuat( quatB );
				}
				int first = b->count;
				b3PushAxisLock( b, quatA, b3InvMulQuat( quatA, quatB ), &joint->angularImpulse );
				joint->perpAxisX = rows[first].angularB;
				joint->perpAxisY = rows[first + 1].angularB;
			}
		}
		break;

		default:
			B3_ASSERT( false );
	}

	return b->count;
}

//--------------------------------------------------------------------------------------------------
// Contact rows
//--------------------------------------------------------------------------------------------------

static void b3SetContactRow( b3AvbdRow* row, b3Vec3 axis, b3Vec3 angularA, b3Vec3 angularB, float* store,
							 b3AvbdRowType type, int span )
{
	*row = (b3AvbdRow){
		.axis = axis,
		.angularA = angularA,
		.angularB = angularB,
		.lambda = *store,
		.stiffness = B3_AVBD_SWEPT_PENALTY,
		.compliance = 1.0f,
		.step = B3_AVBD_SWEPT_DUAL_RATE,
		.upper = FLT_MAX,
		.store = store,
		.type = (uint8_t)type,
		.span = (uint8_t)span,
	};
}

// The jacobians are fixed for the whole step, only the separations move
static int b3BuildContactRows( b3AvbdConstraint* constraint, b3AvbdRow* rows )
{
	b3ManifoldConstraint* m = constraint->manifold;
	int count = 0;

	for ( int i = 0; i < m->pointCount; ++i )
	{
		b3ManifoldConstraintPoint* cp = m->points + i;
		b3SetContactRow( rows + count, m->normal, b3Cross( cp->rA, m->normal ), b3Cross( cp->rB, m->normal ),
						 &cp->normalImpulse, b3_avbdNormal, 1 );
		rows[count].leverArm = cp->leverArm;
		count += 1;
	}

	if ( constraint->friction > 0.0f )
	{
		b3SetContactRow( rows + count, b3Vec3_zero, m->normal, m->normal, &m->twistImpulse, b3_avbdTwist, 1 );
		count += 1;

		b3SetContactRow( rows + count, m->tangent1, b3Cross( m->centerA, m->tangent1 ),
						 b3Cross( m->centerB, m->tangent1 ), &m->frictionImpulse.x, b3_avbdFriction, 2 );
		rows[count].bias = -m->tangentVelocity1;
		count += 1;
		b3SetContactRow( rows + count, m->tangent2, b3Cross( m->centerA, m->tangent2 ),
						 b3Cross( m->centerB, m->tangent2 ), &m->frictionImpulse.y, b3_avbdFriction, 1 );
		rows[count].bias = -m->tangentVelocity2;
		count += 1;
	}
	else
	{
		m->twistImpulse = 0.0f;
		m->frictionImpulse = (b3Vec2){ 0.0f, 0.0f };
	}

	if ( constraint->rollingResistance > 0.0f )
	{
		for ( int i = 0; i < 3; ++i )
		{
			b3SetContactRow( rows + count, b3Vec3_zero, b3_worldAxes[i], b3_worldAxes[i], &m->rollingImpulse.x + i,
							 b3_avbdRolling, i == 0 ? 3 : 1 );
			count += 1;
		}
	}
	else
	{
		m->rollingImpulse = b3Vec3_zero;
	}

	return count;
}

static void b3UpdateContactBias( const b3AvbdConstraint* constraint, b3AvbdWide* wides, const b3BodyState* stateA,
								 const b3BodyState* stateB, float inv_h, float contactSpeed, bool useBias )
{
	const b3ManifoldConstraint* m = constraint->manifold;
	b3Vec3 dp = b3Sub( stateB->deltaPosition, stateA->deltaPosition );
	b3Softness softness = constraint->contact->softness;
	float rate = softness.massScale * softness.biasRate;
	for ( int i = 0; i < m->pointCount; ++i )
	{
		const b3ManifoldConstraintPoint* cp = m->points + i;
		b3Vec3 ds = b3Add( dp, b3Sub( b3RotateVector( stateB->deltaRotation, cp->rB ),
									  b3RotateVector( stateA->deltaRotation, cp->rA ) ) );
		float s = b3Dot( ds, m->normal ) + cp->baseSeparation;
		wides[i >> 2].bias[i & 3] = s > 0.0f ? s * inv_h : ( useBias ? b3MaxFloat( rate * s, -contactSpeed ) : 0.0f );
	}
}

//--------------------------------------------------------------------------------------------------
// Solver
//--------------------------------------------------------------------------------------------------

static bool b3IsFree( const b3AvbdSolver* solver, int bodyIndex )
{
	return bodyIndex != B3_NULL_INDEX && solver->bodies[bodyIndex].mass > 0.0f;
}

static int b3FindRoot( int* parents, int i )
{
	while ( parents[i] != i )
	{
		parents[i] = parents[parents[i]];
		i = parents[i];
	}
	return i;
}

#define B3_AVBD_MAX_FACTOR_NODES 256

// The bounce solve starts from rest, so its penalty is the only thing that sets its accuracy
#define B3_AVBD_RESTITUTION_PENALTY 100.0f

// Block updates allowed per body. Past this a pile is cheaper to sweep than to factor.

#define B3_AVBD_MAX_FILL 6

static int b3FindBlock( const b3GroupFactor* factor, int row, int column )
{
	for ( int i = factor->columnStart[column]; i < factor->columnStart[column + 1]; ++i )
	{
		if ( factor->rows[i] == row )
		{
			return factor->nodeCount + i;
		}
	}
	B3_ASSERT( false );
	return 0;
}

// nodes maps a body index to its node and is only valid for bodies in this group
static b3GroupFactor* b3CreateGroupFactor( const b3AvbdSolver* solver, const b3AvbdGroup* group, int* nodes )
{
	int n = group->bodyCount;
	if ( n > B3_AVBD_MAX_FACTOR_NODES )
	{
		return NULL;
	}

	const int* groupBodies = solver->groupBodies + group->bodyStart;
	int words = ( n + 63 ) / 64;

	// Adjacency, then the elimination picks the node with the fewest neighbors left
	uint64_t* adjacency = b3Alloc( n * words * sizeof( uint64_t ) );
	memset( adjacency, 0, n * words * sizeof( uint64_t ) );
	uint64_t* columns = b3Alloc( n * words * sizeof( uint64_t ) );
	int* order = b3Alloc( 2 * n * sizeof( int ) );
	int* position = order + n;

	for ( int i = 0; i < n; ++i )
	{
		nodes[groupBodies[i]] = i;
		position[i] = B3_NULL_INDEX;
	}

	int constraintCount = 0;
	for ( int i = 0; i < n; ++i )
	{
		const b3AvbdBody* body = solver->bodies + groupBodies[i];
		for ( int j = 0; j < body->refCount; ++j )
		{
			int ref = solver->refs[body->refStart + j];
			const b3AvbdConstraint* constraint = solver->constraints + ( ref >> 1 );
			int other = ( ref & 1 ) ? constraint->indexA : constraint->indexB;
			bool internal = b3IsFree( solver, other ) && solver->bodies[other].group == body->group;
			if ( internal == false )
			{
				constraintCount += 1;
				continue;
			}
			constraintCount += ref & 1;
			int k = nodes[other];
			adjacency[i * words + ( k >> 6 )] |= 1ull << ( k & 63 );
		}
	}

	int blockCount = 0;
	int targetCount = 0;
	for ( int step = 0; step < n; ++step )
	{
		int best = B3_NULL_INDEX;
		int bestDegree = INT_MAX;
		for ( int i = 0; i < n && bestDegree > 1; ++i )
		{
			if ( position[i] != B3_NULL_INDEX )
			{
				continue;
			}
			int degree = 0;
			for ( int w = 0; w < words; ++w )
			{
				degree += b3PopCount64( adjacency[i * words + w] );
			}
			if ( degree < bestDegree )
			{
				best = i;
				bestDegree = degree;
			}
		}

		order[step] = best;
		position[best] = step;
		uint64_t* column = columns + step * words;
		memcpy( column, adjacency + best * words, words * sizeof( uint64_t ) );
		blockCount += bestDegree;
		targetCount += bestDegree * ( bestDegree + 1 ) / 2;
		if ( targetCount > B3_AVBD_MAX_FILL * n )
		{
			b3Free( order, 2 * n * sizeof( int ) );
			b3Free( columns, n * words * sizeof( uint64_t ) );
			b3Free( adjacency, n * words * sizeof( uint64_t ) );
			return NULL;
		}

		// The neighbors become connected to each other and forget this node
		for ( int w = 0; w < words; ++w )
		{
			uint64_t bits = column[w];
			while ( bits != 0 )
			{
				int k = 64 * w + (int)b3CTZ64( bits );
				bits &= bits - 1;
				uint64_t* row = adjacency + k * words;
				for ( int v = 0; v < words; ++v )
				{
					row[v] |= column[v];
				}
				row[k >> 6] &= ~( 1ull << ( k & 63 ) );
				row[best >> 6] &= ~( 1ull << ( best & 63 ) );
			}
		}
	}

	int intCount = n + ( n + 1 ) + blockCount + ( n + 1 ) + targetCount + constraintCount + 3 * constraintCount;
	int headerBytes = b3AvbdAlign( sizeof( b3GroupFactor ) );
	int intBytes = b3AvbdAlign( intCount * sizeof( int ) );
	int updateCount = targetCount <= 2 * n ? targetCount : 0;
	int blockBytes = ( n + 3 * blockCount + updateCount ) * (int)sizeof( b3Matrix6 );
	int byteCount = headerBytes + intBytes + blockBytes + 2 * n * 8 * (int)sizeof( float ) + n * (int)sizeof( bool );
	char* memory = b3Alloc( byteCount );
	b3GroupFactor* factor = (b3GroupFactor*)memory;
	int* ints = (int*)( memory + headerBytes );
	*factor = (b3GroupFactor){ .nodeCount = n, .blockCount = blockCount };
	factor->bodies = ints;
	ints += n;
	factor->columnStart = ints;
	ints += n + 1;
	factor->rows = ints;
	ints += blockCount;
	factor->targetStart = ints;
	ints += n + 1;
	factor->targets = ints;
	ints += targetCount;
	factor->constraints = ints;
	ints += constraintCount;
	factor->slots = ints;
	factor->diagonals = (b3Matrix6*)( memory + headerBytes + intBytes );
	factor->blocks = factor->diagonals + n;
	factor->transposes = factor->blocks + blockCount;
	factor->solved = factor->transposes + blockCount;
	factor->updates = updateCount > 0 ? factor->solved + blockCount : NULL;
	factor->inverses = ( float ( * )[8] )( memory + headerBytes + intBytes + blockBytes );
	factor->rhs = factor->inverses + n;
	factor->dirty = (bool*)( factor->rhs + n );
	memset( factor->dirty, true, n * sizeof( bool ) );

	int cursor = 0;
	for ( int step = 0; step < n; ++step )
	{
		factor->bodies[step] = groupBodies[order[step]];
		factor->columnStart[step] = cursor;
		const uint64_t* column = columns + step * words;
		for ( int w = 0; w < words; ++w )
		{
			uint64_t bits = column[w];
			while ( bits != 0 )
			{
				int row = position[64 * w + (int)b3CTZ64( bits )];
				bits &= bits - 1;
				int j = cursor++;
				while ( j > factor->columnStart[step] && factor->rows[j - 1] > row )
				{
					factor->rows[j] = factor->rows[j - 1];
					j -= 1;
				}
				factor->rows[j] = row;
			}
		}
	}
	factor->columnStart[n] = cursor;

	cursor = 0;
	for ( int step = 0; step < n; ++step )
	{
		factor->targetStart[step] = cursor;
		for ( int i = factor->columnStart[step]; i < factor->columnStart[step + 1]; ++i )
		{
			for ( int j = factor->columnStart[step]; j < i; ++j )
			{
				factor->targets[cursor++] = b3FindBlock( factor, factor->rows[i], factor->rows[j] );
			}
			factor->targets[cursor++] = factor->rows[i];
		}
	}
	factor->targetStart[n] = cursor;

	for ( int i = 0; i < n; ++i )
	{
		nodes[factor->bodies[i]] = i;
	}

	for ( int i = 0; i < n; ++i )
	{
		const b3AvbdBody* body = solver->bodies + factor->bodies[i];
		for ( int j = 0; j < body->refCount; ++j )
		{
			int ref = solver->refs[body->refStart + j];
			const b3AvbdConstraint* constraint = solver->constraints + ( ref >> 1 );
			int other = ( ref & 1 ) ? constraint->indexA : constraint->indexB;
			bool internal = b3IsFree( solver, other ) && solver->bodies[other].group == body->group;
			if ( internal && ( ref & 1 ) == 0 )
			{
				continue;
			}
			int k = factor->constraintCount++;
			factor->constraints[k] = ref >> 1;
			int* slot = factor->slots + 3 * k;
			slot[0] = internal ? nodes[other] : ( ( ref & 1 ) ? B3_NULL_INDEX : i );
			slot[1] = ( ref & 1 ) ? i : B3_NULL_INDEX;
			slot[2] = internal ? b3FindBlock( factor, b3MaxInt( slot[0], slot[1] ), b3MinInt( slot[0], slot[1] ) )
							   : B3_NULL_INDEX;
		}
	}
	B3_ASSERT( factor->constraintCount == constraintCount );

	b3Free( order, 2 * n * sizeof( int ) );
	b3Free( columns, n * words * sizeof( uint64_t ) );
	b3Free( adjacency, n * words * sizeof( uint64_t ) );

	factor->byteCount = byteCount;
	return factor;
}

static void b3AddGroup( b3AvbdSolver* solver, const int* members, int count, int* nodes, bool jointsOnly )
{
	b3AvbdGroup* group = solver->groups + solver->groupCount;
	*group = (b3AvbdGroup){
		.bodyStart = solver->groupBodyCount,
		.bodyCount = count,
		.refStart = solver->groupRefCount,
	};
	for ( int i = 0; i < count; ++i )
	{
		solver->groupBodies[group->bodyStart + i] = members[i];
		solver->bodies[members[i]].group = solver->groupCount;
		group->rotates = group->rotates || solver->bodies[members[i]].rotates;
	}

	group->factor = b3CreateGroupFactor( solver, group, nodes );
	if ( group->factor == NULL && jointsOnly == false )
	{
		for ( int i = 0; i < count; ++i )
		{
			solver->bodies[members[i]].group = B3_NULL_INDEX;
			solver->bodies[members[i]].swept = true;
		}
		return;
	}

	for ( int i = 0; i < count && group->factor == NULL; ++i )
	{
		const b3AvbdBody* body = solver->bodies + members[i];
		for ( int j = 0; j < body->refCount; ++j )
		{
			int ref = solver->refs[body->refStart + j];
			const b3AvbdConstraint* constraint = solver->constraints + ( ref >> 1 );
			int other = ( ref & 1 ) ? constraint->indexA : constraint->indexB;
			if ( b3IsFree( solver, other ) == false || solver->bodies[other].group != solver->groupCount )
			{
				solver->groupRefs[solver->groupRefCount++] = ref;
				group->refCount += 1;
			}
		}
	}

	solver->groupBodyCount += count;
	solver->groupCount += 1;
}

// Everything that touches becomes one group and is solved exactly. Islands too large for that fall back to a group per
// jointed machine, with loose bodies on their own, and sweep between them.
static void b3BuildGroups( b3AvbdSolver* solver )
{
	int n = solver->bodyCount;
	int byteCount = 4 * n * sizeof( int );
	int* parents = b3Alloc( byteCount );
	int* members = parents + n;
	int* starts = members + n;
	int* nodes = starts + n;

	for ( int i = 0; i < n; ++i )
	{
		solver->bodies[i].group = B3_NULL_INDEX;
	}

	for ( int pass = 0; pass < 2; ++pass )
	{
		bool jointsOnly = pass == 1;
		for ( int i = 0; i < n; ++i )
		{
			parents[i] = i;
			starts[i] = 0;
		}
		for ( int i = 0; i < solver->constraintCount; ++i )
		{
			const b3AvbdConstraint* constraint = solver->constraints + i;
			if ( ( jointsOnly && constraint->joint == NULL ) || b3IsFree( solver, constraint->indexA ) == false ||
				 b3IsFree( solver, constraint->indexB ) == false )
			{
				continue;
			}
			int rootA = b3FindRoot( parents, constraint->indexA );
			int rootB = b3FindRoot( parents, constraint->indexB );
			parents[b3MaxInt( rootA, rootB )] = b3MinInt( rootA, rootB );
		}

		// Counting sort by root, so members of a group are contiguous and in body order
		for ( int i = 0; i < n; ++i )
		{
			starts[b3FindRoot( parents, i )] += 1;
		}
		int start = 0;
		for ( int i = 0; i < n; ++i )
		{
			int count = starts[i];
			starts[i] = start;
			start += count;
		}
		for ( int i = 0; i < n; ++i )
		{
			members[starts[parents[i]]++] = i;
		}

		int groupedBefore = solver->groupBodyCount;
		int loose = 0;
		for ( int first = 0; first < n; )
		{
			int root = parents[members[first]];
			int end = starts[root];
			if ( end - first > 1 && solver->bodies[root].group == B3_NULL_INDEX )
			{
				b3AddGroup( solver, members + first, end - first, nodes, jointsOnly );
				loose += solver->bodies[root].group == B3_NULL_INDEX;
			}
			first = end;
		}
		B3_UNUSED( groupedBefore );
		if ( loose == 0 )
		{
			break;
		}
	}

	b3Free( parents, byteCount );
}

// Contacts between a factored group and something that does not move are solved exactly with the group, so they can be
// as stiff as they like. The rest are swept, where a penalty far above the mass only slows things down.
static void b3StiffenGroupContacts( b3AvbdSolver* solver )
{
	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
		if ( constraint->contact == NULL )
		{
			continue;
		}
		int groupA = b3IsFree( solver, constraint->indexA ) ? solver->bodies[constraint->indexA].group : -2;
		int groupB = b3IsFree( solver, constraint->indexB ) ? solver->bodies[constraint->indexB].group : -2;
		int group = groupA == -2 ? groupB : groupA;
		bool exact = ( groupA == groupB && groupA >= 0 ) || groupA == -2 || groupB == -2;
		if ( exact == false || ( group >= 0 && solver->groups[group].factor == NULL ) )
		{
			continue;
		}
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			rows[j].stiffness = B3_AVBD_CONTACT_PENALTY;
			rows[j].step = B3_AVBD_CONTACT_DUAL_RATE;
		}
	}
}

// Find the constraints whose velocities only change where they are solved
static void b3FindOwners( b3AvbdSolver* solver )
{
	for ( int i = 0; i < solver->groupCount; ++i )
	{
		solver->groups[i].isolated = solver->groups[i].factor != NULL;
	}

	for ( int pass = 0; pass < 2; ++pass )
	{
		for ( int i = 0; i < solver->constraintCount; ++i )
		{
			b3AvbdConstraint* constraint = solver->constraints + i;
			const b3AvbdBody* bodyA =
				b3IsFree( solver, constraint->indexA ) ? solver->bodies + constraint->indexA : NULL;
			const b3AvbdBody* bodyB =
				b3IsFree( solver, constraint->indexB ) ? solver->bodies + constraint->indexB : NULL;
			const b3AvbdBody* body = bodyA != NULL ? bodyA : bodyB;
			if ( pass == 1 )
			{
				constraint->owned =
					body != NULL && ( body->group == B3_NULL_INDEX ? bodyA == NULL || bodyB == NULL
																   : solver->groups[body->group].isolated );
			}
			else if ( bodyA != NULL && bodyB != NULL &&
					  ( bodyA->group != bodyB->group || bodyA->group == B3_NULL_INDEX ) )
			{
				if ( bodyA->group != B3_NULL_INDEX )
				{
					solver->groups[bodyA->group].isolated = false;
				}
				if ( bodyB->group != B3_NULL_INDEX )
				{
					solver->groups[bodyB->group].isolated = false;
				}
			}
		}
	}
}

static void b3PackLimits( b3AvbdConstraint* constraint, const b3AvbdRow* rows, b3AvbdWide* wides )
{
	constraint->normalMask = 0;
	constraint->ballMask = 0;
	constraint->limited = false;
	int free = 0;
	for ( int i = 0; i < constraint->rowCount; ++i )
	{
		// Rows inside a span are limited by the first one
		const b3AvbdRow* row = rows + i;
		b3AvbdWide* w = wides + ( i >> 2 );
		bool alone = i >= free && ( row->type == b3_avbdBox || row->type == b3_avbdNormal );
		w->lower[i & 3] = alone ? row->lower : -FLT_MAX;
		w->upper[i & 3] = alone ? row->upper : FLT_MAX;
		w->reach[i & 3] = row->type == b3_avbdBall ? row->upper : row->leverArm;
		w->type[i & 3] = row->type;
		w->span[i & 3] = row->span;
		if ( i < free )
		{
			continue;
		}
		free = i + row->span;
		constraint->normalMask |= row->type == b3_avbdNormal ? 1u << i : 0;
		constraint->ballMask |= alone ? 0 : 1u << i;
		constraint->limited = constraint->limited || alone == false || row->lower != -FLT_MAX || row->upper != FLT_MAX;
	}
}

// b3MulMV and b3Dot for four vectors at once
B3_FORCE_INLINE b3FloatW4 b3GetAngularMassW4( const b3Matrix3* m, b3FloatW4 x, b3FloatW4 y, b3FloatW4 z )
{
	b3FloatW4 sums[3];
	const float* columns[3] = { &m->cx.x, &m->cy.x, &m->cz.x };
	for ( int i = 0; i < 3; ++i )
	{
		sums[i] =
			b3AddW4( b3AddW4( b3MulW4( b3SplatW4( columns[0][i] ), x ), b3MulW4( b3SplatW4( columns[1][i] ), y ) ),
					 b3MulW4( b3SplatW4( columns[2][i] ), z ) );
	}
	return b3AddW4( b3AddW4( b3MulW4( x, sums[0] ), b3MulW4( y, sums[1] ) ), b3MulW4( z, sums[2] ) );
}

static void b3PackRows( b3AvbdSolver* solver, b3AvbdConstraint* constraint )
{
	b3AvbdRow* rows = solver->rows + constraint->rowStart;
	b3AvbdWide* wides = solver->wides + constraint->wideStart;
	int rowCount = constraint->rowCount;
	constraint->fresh = false;

	const b3JointSim* joint = constraint->joint;
	const b3ContactConstraint* contact = constraint->contact;
	const b3Matrix3* invIA = joint != NULL ? &joint->invIA : &contact->invIA;
	const b3Matrix3* invIB = joint != NULL ? &joint->invIB : &contact->invIB;
	b3FloatW4 invMass =
		b3SplatW4( joint != NULL ? joint->invMassA + joint->invMassB : contact->invMassA + contact->invMassB );

	static const b3AvbdRow empty = { .compliance = 1.0f };
	for ( int i = 0; i < rowCount; i += 4 )
	{
		b3AvbdWide* w = wides + ( i >> 2 );
		const b3AvbdRow* r[4];
		float stiffness[4], compliance[4];
		for ( int j = 0; j < 4; ++j )
		{
			r[j] = i + j < rowCount ? rows + i + j : &empty;
			stiffness[j] = r[j]->stiffness;
			compliance[j] = r[j]->compliance;
			w->step[j] = r[j]->soft ? 0.0f : r[j]->step;
			w->lower[j] = -FLT_MAX;
			w->upper[j] = FLT_MAX;
			w->reach[j] = 0.0f;
			w->impulse[j] = r[j]->store != NULL ? *r[j]->store : 0.0f;
		}

		b3FloatW4 c0, c1, c2, c3;
		b3FloatW4 one = b3SplatW4( 1.0f );
		b3FloatW4 zero = b3ZeroW4();
		b3TransposeW4( b3LoadW4( &r[0]->axis.x ), b3LoadW4( &r[1]->axis.x ), b3LoadW4( &r[2]->axis.x ),
					   b3LoadW4( &r[3]->axis.x ), &c0, &c1, &c2, &c3 );
		b3StoreW4( w->axisX, c0 );
		b3StoreW4( w->axisY, c1 );
		b3StoreW4( w->axisZ, c2 );
		b3StoreW4( w->bias, c3 );
		b3FloatW4 k = b3MulW4( invMass, b3AddW4( b3AddW4( b3MulW4( c0, c0 ), b3MulW4( c1, c1 ) ), b3MulW4( c2, c2 ) ) );
		b3TransposeW4( b3LoadW4( &r[0]->angularA.x ), b3LoadW4( &r[1]->angularA.x ), b3LoadW4( &r[2]->angularA.x ),
					   b3LoadW4( &r[3]->angularA.x ), &c0, &c1, &c2, &c3 );
		b3StoreW4( w->angularAX, c0 );
		b3StoreW4( w->angularAY, c1 );
		b3StoreW4( w->angularAZ, c2 );
		b3StoreW4( w->relaxBias, c3 );
		k = b3AddW4( k, b3GetAngularMassW4( invIA, c0, c1, c2 ) );
		b3TransposeW4( b3LoadW4( &r[0]->angularB.x ), b3LoadW4( &r[1]->angularB.x ), b3LoadW4( &r[2]->angularB.x ),
					   b3LoadW4( &r[3]->angularB.x ), &c0, &c1, &c2, &c3 );
		b3StoreW4( w->angularBX, c0 );
		b3StoreW4( w->angularBY, c1 );
		b3StoreW4( w->angularBZ, c2 );
		b3StoreW4( w->lambda, c3 );
		k = b3AddW4( k, b3GetAngularMassW4( invIB, c0, c1, c2 ) );

		b3FloatW4 hasMass = b3GreaterThanW4( k, zero );
		b3FloatW4 mass = b3BlendW4( zero, b3DivW4( one, b3BlendW4( one, k, hasMass ) ), hasMass );
		b3StoreW4( w->mass, mass );
		b3StoreW4( w->penalty, b3DivW4( b3MulW4( mass, b3LoadW4( stiffness ) ), b3LoadW4( compliance ) ) );
	}
	b3PackLimits( constraint, rows, wides );

	constraint->rotates[0] = constraint->indexA != B3_NULL_INDEX && solver->bodies[constraint->indexA].rotates;
	constraint->rotates[1] = constraint->indexB != B3_NULL_INDEX && solver->bodies[constraint->indexB].rotates;
}

static int b3CompareIslandKeys( const void* a, const void* b )
{
	uint64_t x = *(const uint64_t*)a;
	uint64_t y = *(const uint64_t*)b;
	return x < y ? 1 : ( x > y ? -1 : 0 );
}

// The free side's island, or none when neither side moves
static int b3FindIsland( b3AvbdSolver* solver, int* parents, int indexA, int indexB )
{
	if ( b3IsFree( solver, indexA ) )
	{
		return b3FindRoot( parents, indexA );
	}
	return b3IsFree( solver, indexB ) ? b3FindRoot( parents, indexB ) : B3_NULL_INDEX;
}

// Islands by union-find, then the heaviest first onto the lightest part. One part needs no islands.
static void b3BuildParts( b3AvbdSolver* solver, int maxParts )
{
	int n = solver->bodyCount;
	int scratchBytes = b3MaxInt( 1, n ) * (int)( 3 * sizeof( int ) + sizeof( uint64_t ) );
	char* scratch = b3Alloc( scratchBytes );
	uint64_t* keys = (uint64_t*)scratch;
	int* parents = (int*)( keys + n );
	int* weights = parents + n;
	int* partOf = weights + n;

	for ( int i = 0; i < n; ++i )
	{
		parents[i] = i;
		weights[i] = 0;
		partOf[i] = 0;
	}
	for ( int i = 0; i < solver->constraintCount && maxParts > 1; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
		if ( b3IsFree( solver, constraint->indexA ) && b3IsFree( solver, constraint->indexB ) )
		{
			int rootA = b3FindRoot( parents, constraint->indexA );
			int rootB = b3FindRoot( parents, constraint->indexB );
			parents[b3MaxInt( rootA, rootB )] = b3MinInt( rootA, rootB );
		}
	}
	for ( int i = 0; i < solver->guestCount && maxParts > 1; ++i )
	{
		int indexA, indexB;
		b3GetJointBodies( solver->guestJoints[i], &indexA, &indexB );
		if ( b3IsFree( solver, indexA ) && b3IsFree( solver, indexB ) )
		{
			int rootA = b3FindRoot( parents, indexA );
			int rootB = b3FindRoot( parents, indexB );
			parents[b3MaxInt( rootA, rootB )] = b3MinInt( rootA, rootB );
		}
	}

	for ( int i = 0; i < n && maxParts > 1; ++i )
	{
		weights[b3FindRoot( parents, i )] += 1 + solver->bodies[i].refCount;
	}
	int islandCount = 0;
	for ( int i = 0; i < n && maxParts > 1; ++i )
	{
		if ( parents[i] == i )
		{
			keys[islandCount++] = ( (uint64_t)weights[i] << 32 ) | (uint32_t)i;
		}
	}
	qsort( keys, islandCount, sizeof( uint64_t ), b3CompareIslandKeys );

	int partCount = b3MaxInt( 1, b3MinInt( maxParts, islandCount ) );
	int64_t loads[4 * B3_MAX_WORKERS] = { 0 };
	B3_ASSERT( partCount <= 4 * B3_MAX_WORKERS );
	for ( int i = 0; i < islandCount; ++i )
	{
		int lightest = 0;
		for ( int p = 1; p < partCount; ++p )
		{
			lightest = loads[p] < loads[lightest] ? p : lightest;
		}
		partOf[(uint32_t)keys[i]] = lightest;
		loads[lightest] += (int64_t)( keys[i] >> 32 );
	}

	int itemCount = n + solver->constraintCount + solver->groupCount + solver->guestCount;
	solver->partByteCount = partCount * (int)sizeof( b3AvbdPart ) + b3MaxInt( 1, itemCount ) * (int)sizeof( int );
	solver->partMemory = b3Alloc( solver->partByteCount );
	solver->parts = (b3AvbdPart*)solver->partMemory;
	solver->partCount = partCount;
	solver->partBodies = (int*)( solver->parts + partCount );
	solver->partConstraints = solver->partBodies + n;
	solver->partGroups = solver->partConstraints + solver->constraintCount;
	solver->partGuests = solver->partGroups + solver->groupCount;
	b3AvbdPart* parts = solver->parts;
	for ( int p = 0; p < partCount; ++p )
	{
		parts[p] = (b3AvbdPart){ 0 };
	}

	// Count, then place in index order. What touches no free body goes to the first part.
	for ( int pass = 0; pass < 2; ++pass )
	{
		for ( int i = 0; i < n; ++i )
		{
			b3AvbdPart* part = parts + partOf[b3FindRoot( parents, i )];
			if ( pass == 1 )
			{
				solver->partBodies[part->bodyStart + part->bodyCount] = i;
			}
			part->bodyCount += 1;
		}
		for ( int i = 0; i < solver->constraintCount; ++i )
		{
			const b3AvbdConstraint* constraint = solver->constraints + i;
			int island = b3FindIsland( solver, parents, constraint->indexA, constraint->indexB );
			b3AvbdPart* part = parts + ( island == B3_NULL_INDEX ? 0 : partOf[island] );
			if ( pass == 1 )
			{
				solver->partConstraints[part->constraintStart + part->constraintCount] = i;
			}
			part->constraintCount += 1;
		}
		for ( int i = 0; i < solver->groupCount; ++i )
		{
			int first = solver->groupBodies[solver->groups[i].bodyStart];
			b3AvbdPart* part = parts + partOf[b3FindRoot( parents, first )];
			if ( pass == 1 )
			{
				solver->partGroups[part->groupStart + part->groupCount] = i;
			}
			part->groupCount += 1;
		}
		for ( int i = 0; i < solver->guestCount; ++i )
		{
			int indexA, indexB;
			b3GetJointBodies( solver->guestJoints[i], &indexA, &indexB );
			int island = b3FindIsland( solver, parents, indexA, indexB );
			b3AvbdPart* part = parts + ( island == B3_NULL_INDEX ? 0 : partOf[island] );
			if ( pass == 1 )
			{
				solver->partGuests[part->guestStart + part->guestCount] = i;
			}
			part->guestCount += 1;
		}

		if ( pass == 0 )
		{
			int bodyStart = 0, constraintStart = 0, groupStart = 0, guestStart = 0;
			for ( int p = 0; p < partCount; ++p )
			{
				parts[p].bodyStart = bodyStart;
				parts[p].constraintStart = constraintStart;
				parts[p].groupStart = groupStart;
				parts[p].guestStart = guestStart;
				bodyStart += parts[p].bodyCount;
				constraintStart += parts[p].constraintCount;
				groupStart += parts[p].groupCount;
				guestStart += parts[p].guestCount;
				parts[p].bodyCount = parts[p].constraintCount = parts[p].groupCount = parts[p].guestCount = 0;
			}
		}
	}

	// Joints are the first constraints, so each part's come first in its list
	int jointRowStart = solver->jointRowStart;
	int jointWideStart = solver->jointWideStart;
	for ( int p = 0; p < partCount; ++p )
	{
		parts[p].jointRowStart = jointRowStart;
		parts[p].jointWideStart = jointWideStart;
		const int* constraints = solver->partConstraints + parts[p].constraintStart;
		for ( int i = 0; i < parts[p].constraintCount && constraints[i] < solver->jointCount; ++i )
		{
			jointRowStart += B3_AVBD_MAX_JOINT_ROWS;
			jointWideStart += B3_AVBD_WIDE_COUNT( B3_AVBD_MAX_JOINT_ROWS );
		}
	}

	b3Free( scratch, scratchBytes );
}

int b3AvbdGetPartCount( const b3AvbdSolver* solver )
{
	return solver->partCount;
}

void b3AvbdPrepare( b3AvbdSolver* solver, b3StepContext* context )
{
	b3PrepareContactConstraints( context, solver->contacts, solver->manifolds, solver->specs, solver->contactCount );

	for ( int i = 0; i < solver->bodyCount; ++i )
	{
		b3BodySim* sim = context->sims + i;
		b3AvbdBody* body = solver->bodies + i;
		*body = (b3AvbdBody){ 0 };
		if ( sim->invMass > 0.0f && ( context->states[i].flags & b3_dynamicFlag ) )
		{
			body->mass = 1.0f / sim->invMass;
			body->rotates = b3IsZeroMatrix( sim->invInertiaWorld ) == false;
			b3Matrix3 q = b3MakeMatrixFromQuat( sim->transform.q );
			body->inertia = b3MulMM( b3MulMM( q, sim->inertia ), b3Transpose( q ) );
		}
	}

	int rowCount = 0;
	int wideCount = 0;
	int constraintCount = 0;

	for ( int i = 0; i < solver->jointCount; ++i )
	{
		b3JointSim* joint = solver->joints[i];
		b3PrepareJoint( joint, context );
		b3AvbdConstraint* constraint = solver->constraints + constraintCount++;
		*constraint = (b3AvbdConstraint){ .joint = joint };
		b3GetJointBodies( joint, &constraint->indexA, &constraint->indexB );
	}

	for ( int i = 0; i < solver->guestCount; ++i )
	{
		b3PrepareJoint( solver->guestJoints[i], context );
	}

	for ( int i = 0; i < solver->contactCount; ++i )
	{
		b3ContactConstraint* contact = solver->contacts + i;
		for ( int j = 0; j < contact->manifoldCount; ++j )
		{
			b3AvbdConstraint* constraint = solver->constraints + constraintCount++;
			*constraint = (b3AvbdConstraint){
				.indexA = contact->indexA,
				.indexB = contact->indexB,
				.rowStart = rowCount,
				.wideStart = wideCount,
				.friction = contact->friction,
				.rollingResistance = contact->rollingResistance,
				.contact = contact,
				.manifold = contact->constraints + j,
			};
			constraint->rowCount = b3BuildContactRows( constraint, solver->rows + rowCount );
			for ( int j = 0; j < constraint->rowCount; ++j )
			{
				const b3AvbdRow* row = solver->rows + rowCount + j;
				if ( row->type == b3_avbdNormal )
				{
					constraint->normalLoad += row->lambda;
					constraint->twistLoad += row->leverArm * row->lambda;
				}
			}
			rowCount += constraint->rowCount;
			wideCount += B3_AVBD_WIDE_COUNT( constraint->rowCount );
		}
	}
	solver->constraintCount = constraintCount;
	solver->jointRowStart = rowCount;
	solver->jointWideStart = wideCount;

	// Which constraints touch each body
	for ( int pass = 0; pass < 2; ++pass )
	{
		for ( int i = 0; i < constraintCount; ++i )
		{
			int indices[2] = { solver->constraints[i].indexA, solver->constraints[i].indexB };
			for ( int side = 0; side < 2; ++side )
			{
				if ( indices[side] == B3_NULL_INDEX )
				{
					continue;
				}
				b3AvbdBody* body = solver->bodies + indices[side];
				if ( body->mass == 0.0f )
				{
					continue;
				}
				if ( pass == 1 )
				{
					solver->refs[body->refStart + body->refCount] = 2 * i + side;
				}
				body->refCount += 1;
			}
		}

		if ( pass == 0 )
		{
			int start = 0;
			for ( int i = 0; i < solver->bodyCount; ++i )
			{
				solver->bodies[i].refStart = start;
				start += solver->bodies[i].refCount;
				solver->bodies[i].refCount = 0;
			}
		}
	}

	b3BuildGroups( solver );
	b3FindOwners( solver );
	b3StiffenGroupContacts( solver );

	for ( int i = solver->jointCount; i < constraintCount; ++i )
	{
		b3PackRows( solver, solver->constraints + i );
	}

	b3BuildParts( solver, context->workerCount > 1 ? 4 * context->workerCount : 1 );
}

// dot( j, v ) for four rows, given three arrays of four in a row
B3_FORCE_INLINE b3FloatW4 b3DotRowsW4( const float* j, b3FloatW4 x, b3FloatW4 y, b3FloatW4 z )
{
	return b3AddW4( b3AddW4( b3MulW4( b3LoadW4( j ), x ), b3MulW4( b3LoadW4( j + 4 ), y ) ),
					b3MulW4( b3LoadW4( j + 8 ), z ) );
}

static void b3ComputeResiduals( b3AvbdConstraint* constraint, b3AvbdWide* wides, const b3BodyState* stateA,
								const b3BodyState* stateB )
{
	if ( constraint->fresh )
	{
		return;
	}

	b3Vec3 v = b3Sub( stateB->linearVelocity, stateA->linearVelocity );
	b3FloatW4 vx = b3SplatW4( v.x );
	b3FloatW4 vy = b3SplatW4( v.y );
	b3FloatW4 vz = b3SplatW4( v.z );
	b3FloatW4 ax = b3SplatW4( stateA->angularVelocity.x );
	b3FloatW4 ay = b3SplatW4( stateA->angularVelocity.y );
	b3FloatW4 az = b3SplatW4( stateA->angularVelocity.z );
	b3FloatW4 bx = b3SplatW4( stateB->angularVelocity.x );
	b3FloatW4 by = b3SplatW4( stateB->angularVelocity.y );
	b3FloatW4 bz = b3SplatW4( stateB->angularVelocity.z );

	int wideCount = B3_AVBD_WIDE_COUNT( constraint->rowCount );
	for ( int i = 0; i < wideCount; ++i )
	{
		b3AvbdWide* w = wides + i;
		b3FloatW4 residual = b3AddW4( b3DotRowsW4( w->axisX, vx, vy, vz ), b3DotRowsW4( w->angularBX, bx, by, bz ) );
		residual = b3SubW4( residual, b3DotRowsW4( w->angularAX, ax, ay, az ) );
		b3StoreW4( w->residual, b3AddW4( residual, b3LoadW4( w->bias ) ) );
	}
}

// Cut spans of rows down to the length they may have
static uint32_t b3LimitBalls( const b3AvbdConstraint* constraint, const b3AvbdWide* wides, bool carriedLoad,
							  float* impulses, float* stiffness )
{
	float normalLoad = constraint->normalLoad;
	float twistLoad = constraint->twistLoad;
	if ( carriedLoad == false )
	{
		normalLoad = 0.0f;
		twistLoad = 0.0f;
		for ( uint32_t mask = constraint->normalMask; mask != 0; mask &= mask - 1 )
		{
			int i = (int)b3CTZ32( mask );
			normalLoad += impulses[i];
			twistLoad += wides[i >> 2].reach[i & 3] * impulses[i];
		}
	}

	uint32_t clampMask = 0;
	for ( uint32_t mask = constraint->ballMask; mask != 0; mask &= mask - 1 )
	{
		int i = (int)b3CTZ32( mask );
		const b3AvbdWide* w = wides + ( i >> 2 );
		float radius = 0.0f;
		switch ( w->type[i & 3] )
		{
			case b3_avbdBall:
				radius = w->reach[i & 3];
				break;

			case b3_avbdTwist:
				radius = constraint->friction * twistLoad;
				break;

			case b3_avbdFriction:
				radius = constraint->friction * normalLoad;
				break;

			case b3_avbdRolling:
				radius = constraint->rollingResistance * normalLoad;
				break;

			default:
				B3_ASSERT( false );
		}

		int span = w->span[i & 3];
		float lengthSquared = 0.0f;
		for ( int j = 0; j < span; ++j )
		{
			lengthSquared += impulses[i + j] * impulses[i + j];
		}

		if ( lengthSquared > radius * radius )
		{
			// Sliding at the limit. The impulse still turns with the velocity, like a spring softened by this ratio.
			float ratio = radius / sqrtf( lengthSquared );
			clampMask |= 1u << i;
			for ( int j = 0; j < span; ++j )
			{
				impulses[i + j] *= ratio;
				stiffness[i + j] *= ratio;
			}
		}
	}

	return clampMask;
}

// Impulse of every row at the velocities the residuals are for. The stiffness is the penalty, or less where a clamp has
// cut the row off from the velocity.
// Friction is limited by the load at these velocities, or by the load carried in the constraint.
B3_FORCE_INLINE uint32_t b3EvaluateRows( const b3AvbdConstraint* constraint, const b3AvbdWide* wides, bool carriedLoad,
										 float* impulses, float* stiffness )
{
	uint32_t clampMask = 0;
	for ( int i = 0; i < constraint->rowCount; i += 4 )
	{
		const b3AvbdWide* w = wides + ( i >> 2 );
		b3FloatW4 penalty = b3LoadW4( w->penalty );
		b3FloatW4 impulse = b3SubW4( b3LoadW4( w->lambda ), b3MulW4( penalty, b3LoadW4( w->residual ) ) );
		if ( constraint->limited )
		{
			b3FloatW4 lower = b3LoadW4( w->lower );
			b3FloatW4 upper = b3LoadW4( w->upper );
			b3FloatW4 outside = b3OrW4( b3LessThanW4( impulse, lower ), b3GreaterThanW4( impulse, upper ) );
			int mask = b3MoveMaskW4( outside );
			if ( mask != 0 )
			{
				// Secant stiffness. Cutting it to zero makes a motor at its limit flip from side to side. A contact
				// that lets go is cut to zero by the same rule.
				b3FloatW4 p = b3BlendW4( impulse, b3MinW4( b3MaxW4( impulse, lower ), upper ), outside );
				b3FloatW4 ratio = b3AbsW4( b3DivW4( p, b3BlendW4( b3SplatW4( 1.0f ), impulse, outside ) ) );
				penalty = b3BlendW4( penalty, b3MulW4( penalty, ratio ), outside );
				impulse = p;
				clampMask |= (uint32_t)mask << i;
			}
		}
		b3StoreW4( impulses + i, impulse );
		b3StoreW4( stiffness + i, penalty );
	}
	if ( constraint->ballMask != 0 )
	{
		clampMask |= b3LimitBalls( constraint, wides, carriedLoad, impulses, stiffness );
	}
	return clampMask;
}

// Friction at an edge can lift the edge it loads. Taking the load from the latest velocities then flips between full
// friction and no contact and never settles, so the load is corrected part of the way, at a rate found by the secant
// rule.
static void b3CorrectLoad( b3AvbdConstraint* constraint, const b3AvbdWide* wides, int step )
{
	if ( constraint->manifold == NULL )
	{
		return;
	}

	if ( step == 0 )
	{
		// Start from the load of the previous iteration
		constraint->loadMiss = 0.0f;
		constraint->loadRate = 0.5f;
		return;
	}

	float normalSum = 0.0f;
	float twistSum = 0.0f;
	for ( uint32_t mask = constraint->normalMask; mask != 0; mask &= mask - 1 )
	{
		int i = (int)b3CTZ32( mask );
		const b3AvbdWide* w = wides + ( i >> 2 );
		float impulse = b3MaxFloat( 0.0f, w->lambda[i & 3] - w->penalty[i & 3] * w->residual[i & 3] );
		normalSum += impulse;
		twistSum += w->reach[i & 3] * impulse;
	}

	float miss = normalSum - constraint->normalLoad;
	float change = miss - constraint->loadMiss;
	if ( step > 1 && b3AbsFloat( change ) > FLT_EPSILON )
	{
		constraint->loadRate = b3ClampFloat( -constraint->loadRate * constraint->loadMiss / change, 0.1f, 1.0f );
	}
	constraint->loadMiss = miss;
	constraint->normalLoad += constraint->loadRate * miss;
	constraint->twistLoad += constraint->loadRate * ( twistSum - constraint->twistLoad );
}

static void b3RecordStep( b3AvbdConstraint* constraint, b3AvbdWide* wides, uint32_t clampMask, const float* impulses,
						  const float* stiffness )
{
	constraint->clamped = clampMask != 0;
	for ( int i = 0; i < constraint->rowCount; i += 4 )
	{
		b3AvbdWide* w = wides + ( i >> 2 );
		b3StoreW4( w->stepResidual, b3LoadW4( w->residual ) );
		b3StoreW4( w->stepImpulse, b3LoadW4( impulses + i ) );
		b3StoreW4( w->stepStiffness, b3LoadW4( stiffness + i ) );
	}
}

B3_FORCE_INLINE void b3StoreImpulses( const b3AvbdConstraint* constraint, b3AvbdWide* wides, const float* impulses )
{
	for ( int i = 0; i < constraint->rowCount; i += 4 )
	{
		b3StoreW4( wides[i >> 2].impulse, b3LoadW4( impulses + i ) );
	}
}

B3_FORCE_INLINE bool b3SameW4( const float* a, const float* b )
{
	return b3MoveMaskW4( b3EqualsW4( b3LoadW4( a ), b3LoadW4( b ) ) ) == 0xF;
}

// Limits make the problem nonlinear. Compare the impulses the latest step acted with to the ones allowed at the
// velocity it arrived at. If they differ the step applied a force that does not exist and needs another.
static bool b3IsSettled( const b3AvbdSolver* solver, const b3BodyState* states, int constraintIndex )
{
	b3AvbdConstraint* constraint = solver->constraints + constraintIndex;
	if ( constraint->limited == false && constraint->clamped == false )
	{
		return true;
	}

	b3AvbdWide* wides = solver->wides + constraint->wideStart;
	const b3BodyState* stateA =
		constraint->indexA == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexA;
	const b3BodyState* stateB =
		constraint->indexB == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexB;
	b3ComputeResiduals( constraint, wides, stateA, stateB );
	constraint->fresh = constraint->owned;

	float impulses[B3_AVBD_MAX_JOINT_ROWS];
	float stiffness[B3_AVBD_MAX_JOINT_ROWS];
	uint32_t clampMask = b3EvaluateRows( constraint, wides, false, impulses, stiffness );
	b3StoreImpulses( constraint, wides, impulses );
	constraint->evaluated = constraint->owned;
	if ( clampMask == 0 && constraint->clamped == false )
	{
		return true;
	}

	float error = 0.0f;
	float total = 0.0f;
	for ( int i = 0; i < constraint->rowCount; ++i )
	{
		const b3AvbdWide* w = wides + ( i >> 2 );
		int lane = i & 3;
		float change = w->residual[lane] - w->stepResidual[lane];
		float applied = w->stepImpulse[lane] - w->stepStiffness[lane] * change;
		error += b3AbsFloat( impulses[i] - applied );
		total += b3AbsFloat( impulses[i] );
	}
	return error <= B3_AVBD_LIMIT_TOLERANCE * total + FLT_EPSILON;
}

// Factor a symmetric positive definite matrix in place as LDL^T. Row j of the block holds column j of the lower
// triangle.
B3_FORCE_INLINE void b3FactorBlock( b3Matrix6 a, float* inverses, int n )
{
	float d[6];
	for ( int j = 0; j < n; ++j )
	{
		b3FloatW4 linear = b3LoadW4( a[j] );
		b3FloatW4 angular = b3LoadW4( a[j] + 4 );
		for ( int k = 0; k < j; ++k )
		{
			b3FloatW4 work = b3SplatW4( a[k][B3_LANE( j )] * d[k] );
			linear = b3SubW4( linear, b3MulW4( b3LoadW4( a[k] ), work ) );
			angular = b3SubW4( angular, b3MulW4( b3LoadW4( a[k] + 4 ), work ) );
		}

		float column[8];
		b3StoreW4( column, linear );
		b3StoreW4( column + 4, angular );
		float pivot = column[B3_LANE( j )];
		float inverse = pivot > 0.0f ? 1.0f / pivot : 0.0f;
		d[j] = pivot;
		inverses[j] = inverse;
		b3StoreW4( a[j], b3MulW4( linear, b3SplatW4( inverse ) ) );
		b3StoreW4( a[j] + 4, b3MulW4( angular, b3SplatW4( inverse ) ) );
	}
}

B3_FORCE_INLINE void b3SolveFactored( const b3Matrix6 a, const float* inverses, float* b, int n )
{
	float x[6];
	for ( int i = 0; i < n; ++i )
	{
		float s = b[B3_LANE( i )];
		for ( int k = 0; k < i; ++k )
		{
			s -= a[k][B3_LANE( i )] * x[k];
		}
		x[i] = s;
	}
	for ( int i = n - 1; i >= 0; --i )
	{
		float s = x[i] * inverses[i];
		for ( int k = i + 1; k < n; ++k )
		{
			s -= a[i][B3_LANE( k )] * x[k];
		}
		x[i] = s;
	}
	for ( int i = 0; i < n; ++i )
	{
		b[B3_LANE( i )] = x[i];
	}
}

// Solve for the rows of an off diagonal block, given by column
static void b3SolveFactoredBlock( const b3Matrix6 a, const float* inverses, const b3Matrix6 b, b3Matrix6 out )
{
	for ( int part = 0; part < 8; part += 4 )
	{
		b3FloatW4 x[6];
		for ( int i = 0; i < 6; ++i )
		{
			b3FloatW4 s = b3LoadW4( b[i] + part );
			for ( int k = 0; k < i; ++k )
			{
				s = b3SubW4( s, b3MulW4( b3SplatW4( a[k][B3_LANE( i )] ), x[k] ) );
			}
			x[i] = s;
		}
		for ( int i = 5; i >= 0; --i )
		{
			b3FloatW4 s = b3MulW4( x[i], b3SplatW4( inverses[i] ) );
			for ( int k = i + 1; k < 6; ++k )
			{
				s = b3SubW4( s, b3MulW4( b3SplatW4( a[i][B3_LANE( k )] ), x[k] ) );
			}
			x[i] = s;
			b3StoreW4( out[i] + part, s );
		}
	}
}

static void b3TransposeBlock( const b3Matrix6 a, b3Matrix6 out )
{
	b3FloatW4 zero = b3ZeroW4();
	for ( int row = 0; row < 2; ++row )
	{
		for ( int column = 0; column < 2; ++column )
		{
			b3FloatW4 c0, c1, c2, c3;
			const float ( *r )[8] = a + 3 * row;
			b3TransposeW4( b3LoadW4( r[0] + 4 * column ), b3LoadW4( r[1] + 4 * column ), b3LoadW4( r[2] + 4 * column ),
						   zero, &c0, &c1, &c2, &c3 );
			float ( *o )[8] = out + 3 * column;
			b3StoreW4( o[0] + 4 * row, c0 );
			b3StoreW4( o[1] + 4 * row, c1 );
			b3StoreW4( o[2] + 4 * row, c2 );
		}
	}
}

// One side of four rows
typedef struct b3SideRows
{
	b3FloatW4 linear[4];
	b3FloatW4 angular[4];
} b3SideRows;

B3_FORCE_INLINE b3SideRows b3GetSideRows( const b3AvbdConstraint* constraint, const b3AvbdWide* w, int side )
{
	b3SideRows rows;
	b3FloatW4 zero = b3ZeroW4();
	b3TransposeW4( b3LoadW4( w->axisX ), b3LoadW4( w->axisY ), b3LoadW4( w->axisZ ), zero, rows.linear + 0,
				   rows.linear + 1, rows.linear + 2, rows.linear + 3 );
	if ( constraint->rotates[side] )
	{
		const float* x = side == 0 ? w->angularAX : w->angularBX;
		b3TransposeW4( b3LoadW4( x ), b3LoadW4( x + 4 ), b3LoadW4( x + 8 ), zero, rows.angular + 0, rows.angular + 1,
					   rows.angular + 2, rows.angular + 3 );
	}
	else
	{
		rows.angular[0] = rows.angular[1] = rows.angular[2] = rows.angular[3] = zero;
	}
	return rows;
}

// Impulses on one side of a constraint
B3_FORCE_INLINE void b3AddImpulses( float* g, const b3AvbdConstraint* constraint, const b3AvbdWide* wides, int side,
									const float* impulses )
{
	b3FloatW4 linear = b3LoadW4( g );
	b3FloatW4 angular = b3LoadW4( g + 4 );
	for ( int i = 0; i < constraint->rowCount; i += 4 )
	{
		b3SideRows rows = b3GetSideRows( constraint, wides + ( i >> 2 ), side );
		int count = b3MinInt( 4, constraint->rowCount - i );
		for ( int j = 0; j < count; ++j )
		{
			b3FloatW4 p = b3SplatW4( side == 0 ? -impulses[i + j] : impulses[i + j] );
			linear = b3AddW4( linear, b3MulW4( p, rows.linear[j] ) );
			angular = b3AddW4( angular, b3MulW4( p, rows.angular[j] ) );
		}
	}
	b3StoreW4( g, linear );
	b3StoreW4( g + 4, angular );
}

// The columns of k * J * J^T, lower triangle
B3_FORCE_INLINE void b3AddRow( b3FloatW4* a, b3FloatW4 linear, b3FloatW4 angular, const float* j, const float* w,
							   float k )
{
	b3FloatW4 scale = b3SplatW4( k );
	linear = b3MulW4( scale, linear );
	angular = b3MulW4( scale, angular );
	for ( int c = 0; c < 3; ++c )
	{
		// Angular rows have no linear part, and the rows of a point constraint lie along the world axes
		if ( j[c] != 0.0f )
		{
			b3FloatW4 s = b3SplatW4( j[c] );
			a[c] = b3AddW4( a[c], b3MulW4( linear, s ) );
			a[3 + c] = b3AddW4( a[3 + c], b3MulW4( angular, s ) );
		}
		a[6 + c] = b3AddW4( a[6 + c], b3MulW4( angular, b3SplatW4( w[c] ) ) );
	}
}

B3_FORCE_INLINE void b3LoadBlock( b3FloatW4* columns, const b3Matrix6 a )
{
	for ( int c = 0; c < 3; ++c )
	{
		columns[c] = b3LoadW4( a[c] );
		columns[3 + c] = b3LoadW4( a[c] + 4 );
		columns[6 + c] = b3LoadW4( a[3 + c] + 4 );
	}
}

B3_FORCE_INLINE void b3StoreBlock( b3Matrix6 a, const b3FloatW4* columns )
{
	for ( int c = 0; c < 3; ++c )
	{
		b3StoreW4( a[c], columns[c] );
		b3StoreW4( a[c] + 4, columns[3 + c] );
		b3StoreW4( a[3 + c] + 4, columns[6 + c] );
	}
}

typedef enum b3KeptStiffness
{
	b3_keptSideA,
	b3_keptSideB,
	b3_keptStep,
} b3KeptStiffness;

B3_FORCE_INLINE const float* b3GetKeptStiffness( const b3AvbdWide* w, b3KeptStiffness kept )
{
	return kept == b3_keptStep ? w->stepStiffness : w->sideStiffness[kept];
}

// Stiffness on one side of a constraint
static void b3AddStiffness( b3Matrix6 a, const b3AvbdConstraint* constraint, const b3AvbdWide* wides, int side,
							b3KeptStiffness kept )
{
	b3FloatW4 columns[9];
	b3LoadBlock( columns, a );
	for ( int i = 0; i < constraint->rowCount; i += 4 )
	{
		const b3AvbdWide* w = wides + ( i >> 2 );
		const float* stiffness = b3GetKeptStiffness( w, kept );
		const float* x = side == 0 ? w->angularAX : w->angularBX;
		bool rotates = constraint->rotates[side];
		b3SideRows rows = b3GetSideRows( constraint, w, side );
		int count = b3MinInt( 4, constraint->rowCount - i );
		for ( int j = 0; j < count; ++j )
		{
			if ( stiffness[j] != 0.0f )
			{
				const float l[3] = { w->axisX[j], w->axisY[j], w->axisZ[j] };
				const float r[3] = { rotates ? x[j] : 0.0f, rotates ? x[4 + j] : 0.0f, rotates ? x[8 + j] : 0.0f };
				b3AddRow( columns, rows.linear[j], rows.angular[j], l, r, stiffness[j] );
			}
		}
	}
	b3StoreBlock( a, columns );
}

// The part of the matrix and the right side that comes from the body itself
static void b3StartBlock( b3Matrix6 a, const b3AvbdBody* body )
{
	memset( a, 0, sizeof( b3Matrix6 ) );
	a[0][0] = a[1][1] = a[2][2] = body->mass;
	if ( body->rotates )
	{
		a[3][4] = body->inertia.cx.x;
		a[3][5] = body->inertia.cx.y;
		a[3][6] = body->inertia.cx.z;
		a[4][5] = body->inertia.cy.y;
		a[4][6] = body->inertia.cy.z;
		a[5][6] = body->inertia.cz.z;
	}
	else
	{
		a[3][4] = a[4][5] = a[5][6] = 1.0f;
	}
}

static void b3StartRhs( float* g, const b3AvbdBody* body, const b3BodyState* state )
{
	float m = body->mass;
	b3Vec3 dv = b3Sub( body->linearTarget, state->linearVelocity );
	b3Vec3 dw = b3Vec3_zero;
	if ( body->rotates )
	{
		dw = b3MulMV( body->inertia, b3Sub( body->angularTarget, state->angularVelocity ) );
	}
	g[0] = m * dv.x;
	g[1] = m * dv.y;
	g[2] = m * dv.z;
	g[3] = 0.0f;
	g[4] = dw.x;
	g[5] = dw.y;
	g[6] = dw.z;
	g[7] = 0.0f;
}

static void b3ApplyStep( b3BodyState* state, const b3AvbdBody* body, const float* x )
{
	state->linearVelocity = b3Add( state->linearVelocity, (b3Vec3){ x[0], x[1], x[2] } );
	if ( body->rotates )
	{
		state->angularVelocity = b3Add( state->angularVelocity, (b3Vec3){ x[4], x[5], x[6] } );
	}
}

static void b3StepBody( b3AvbdSolver* solver, b3BodyState* states, int bodyIndex, int step )
{
	b3AvbdBody* body = solver->bodies + bodyIndex;
	b3BodyFactor* factor = solver->bodyFactors + bodyIndex;
	b3BodyState* state = states + bodyIndex;

	float g[8];
	b3StartRhs( g, body, state );

	bool same = body->factored;
	const int* refs = solver->refs + body->refStart;
	for ( int i = 0; i < body->refCount; ++i )
	{
		int side = refs[i] & 1;
		b3AvbdConstraint* constraint = solver->constraints + ( refs[i] >> 1 );
		b3AvbdWide* wides = solver->wides + constraint->wideStart;
		const b3BodyState* stateA =
			constraint->indexA == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexA;
		const b3BodyState* stateB =
			constraint->indexB == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexB;

		b3ComputeResiduals( constraint, wides, stateA, stateB );
		constraint->fresh = false;

		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		if ( body->swept )
		{
			b3EvaluateRows( constraint, wides, false, impulses, stiffness );
		}
		else
		{
			b3CorrectLoad( constraint, wides, step );
			uint32_t clampMask = b3EvaluateRows( constraint, wides, true, impulses, stiffness );
			b3RecordStep( constraint, wides, clampMask, impulses, stiffness );
		}

		for ( int j = 0; j < constraint->rowCount; j += 4 )
		{
			float* kept = wides[j >> 2].sideStiffness[side];
			same = same && b3SameW4( kept, stiffness + j );
			b3StoreW4( kept, b3LoadW4( stiffness + j ) );
		}
		b3AddImpulses( g, constraint, wides, side, impulses );
	}

	if ( same == false )
	{
		b3StartBlock( factor->block, body );
		for ( int i = 0; i < body->refCount; ++i )
		{
			int side = refs[i] & 1;
			const b3AvbdConstraint* constraint = solver->constraints + ( refs[i] >> 1 );
			b3AddStiffness( factor->block, constraint, solver->wides + constraint->wideStart, side,
							side == 0 ? b3_keptSideA : b3_keptSideB );
		}
		b3FactorBlock( factor->block, factor->inverse, 6 );
		body->factored = true;
	}

	b3SolveFactored( factor->block, factor->inverse, g, 6 );
	b3ApplyStep( state, body, g );
}

// Take up what the penalties left over
static void b3UpdateMultiplier( b3AvbdSolver* solver, const b3BodyState* states, b3AvbdConstraint* constraint )
{
	b3AvbdWide* wides = solver->wides + constraint->wideStart;
	const b3BodyState* stateA =
		constraint->indexA == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexA;
	const b3BodyState* stateB =
		constraint->indexB == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexB;
	b3ComputeResiduals( constraint, wides, stateA, stateB );

	float impulses[B3_AVBD_MAX_JOINT_ROWS];
	float stiffness[B3_AVBD_MAX_JOINT_ROWS];
	if ( constraint->fresh && constraint->evaluated )
	{
		for ( int i = 0; i < constraint->rowCount; i += 4 )
		{
			b3StoreW4( impulses + i, b3LoadW4( wides[i >> 2].impulse ) );
		}
	}
	else
	{
		b3EvaluateRows( constraint, wides, false, impulses, stiffness );
		b3StoreImpulses( constraint, wides, impulses );
	}

	// The residuals last until something moves, the impulses only until the multipliers change
	constraint->fresh = constraint->owned;
	constraint->evaluated = false;

	int pointCount = constraint->manifold != NULL ? constraint->manifold->pointCount : 0;
	for ( int i = 0; i < pointCount; ++i )
	{
		// A contact's multiplier holds what keeps it from going further in, and at most one push out of the
		// overlap on top. Without the cap, a body wedged between contacts that can not all push out at once (a
		// player inside a hull) winds the multiplier up step after step, and the machine is flung when it lets go.
		const b3AvbdWide* w = wides + ( i >> 2 );
		int lane = i & 3;
		if ( ( constraint->normalMask & ( 1u << i ) ) != 0 && w->bias[lane] < 0.0f )
		{
			float hold = b3MaxFloat( impulses[i] + w->penalty[lane] * w->bias[lane], 0.0f );
			impulses[i] = b3MinFloat( impulses[i], hold - w->mass[lane] * w->bias[lane] );
		}
	}

	for ( int i = 0; i < constraint->rowCount; i += 4 )
	{
		b3AvbdWide* w = wides + ( i >> 2 );
		b3FloatW4 lambda = b3LoadW4( w->lambda );
		b3FloatW4 miss = b3SubW4( b3LoadW4( impulses + i ), lambda );
		b3StoreW4( w->lambda, b3AddW4( lambda, b3MulW4( b3LoadW4( w->step ), miss ) ) );
	}
}

static void b3SolveBody( b3AvbdSolver* solver, b3BodyState* states, int bodyIndex )
{
	const b3AvbdBody* body = solver->bodies + bodyIndex;
	if ( body->refCount == 0 )
	{
		return;
	}

	int stepCount = body->swept ? 1 : B3_AVBD_MAX_LIMIT_STEPS;
	for ( int step = 0; step < stepCount; ++step )
	{
		b3StepBody( solver, states, bodyIndex, step );
		bool changed = false;
		for ( int i = 0; i < body->refCount && step + 1 < stepCount && changed == false; ++i )
		{
			changed = b3IsSettled( solver, states, solver->refs[body->refStart + i] >> 1 ) == false;
		}
		if ( changed == false )
		{
			break;
		}
	}
}

static void b3UpdateGroupArms( b3AvbdSolver* solver, b3StepContext* context, int groupIndex )
{
	b3AvbdGroup* group = solver->groups + groupIndex;
	const int* indices = solver->groupBodies + group->bodyStart;
	b3Pos origin = context->sims[indices[0]].center;
	b3Vec3 center = b3Vec3_zero;
	float mass = 0.0f;
	for ( int j = 0; j < group->bodyCount; ++j )
	{
		int index = indices[j];
		b3Vec3 arm = b3Add( b3SubPos( context->sims[index].center, origin ), context->states[index].deltaPosition );
		solver->arms[index] = arm;
		center = b3MulAdd( center, solver->bodies[index].mass, arm );
		mass += solver->bodies[index].mass;
	}
	center = b3MulSV( 1.0f / mass, center );
	for ( int j = 0; j < group->bodyCount; ++j )
	{
		solver->arms[indices[j]] = b3Sub( solver->arms[indices[j]], center );
	}
	group->center = center;
	group->mass = mass;
}

// Move a whole jointed group as one rigid body. Its joints do not feel it, so only outside forces matter.
static void b3SolveGroup( b3AvbdSolver* solver, b3BodyState* states, const b3AvbdGroup* group )
{
	b3Matrix6 a = { 0 };
	float g[8] = { 0 };
	b3Vec3 linear = b3Vec3_zero;
	b3Vec3 angular = b3Vec3_zero;
	int n = group->rotates ? 6 : 3;

	a[0][0] = a[1][1] = a[2][2] = group->mass;

	const int* indices = solver->groupBodies + group->bodyStart;
	for ( int i = 0; i < group->bodyCount; ++i )
	{
		int index = indices[i];
		const b3AvbdBody* body = solver->bodies + index;
		b3Vec3 r = solver->arms[index];
		b3Vec3 p = b3MulSV( body->mass, b3Sub( body->linearTarget, states[index].linearVelocity ) );
		linear = b3Add( linear, p );
		angular = b3Add( angular, b3Cross( r, p ) );
		float m = body->mass;
		a[3][4] += m * ( r.y * r.y + r.z * r.z );
		a[4][5] += m * ( r.x * r.x + r.z * r.z );
		a[5][6] += m * ( r.x * r.x + r.y * r.y );
		a[3][5] -= m * r.x * r.y;
		a[3][6] -= m * r.x * r.z;
		a[4][6] -= m * r.y * r.z;
		if ( body->rotates )
		{
			b3Vec3 dw = b3Sub( body->angularTarget, states[index].angularVelocity );
			angular = b3Add( angular, b3MulMV( body->inertia, dw ) );
			a[3][4] += body->inertia.cx.x;
			a[3][5] += body->inertia.cx.y;
			a[3][6] += body->inertia.cx.z;
			a[4][5] += body->inertia.cy.y;
			a[4][6] += body->inertia.cy.z;
			a[5][6] += body->inertia.cz.z;
		}
	}
	g[0] = linear.x;
	g[1] = linear.y;
	g[2] = linear.z;
	g[4] = angular.x;
	g[5] = angular.y;
	g[6] = angular.z;

	const int* refs = solver->groupRefs + group->refStart;
	b3FloatW4 columns[9];
	b3LoadBlock( columns, a );
	for ( int i = 0; i < group->refCount; ++i )
	{
		int side = refs[i] & 1;
		b3AvbdConstraint* constraint = solver->constraints + ( refs[i] >> 1 );
		b3AvbdWide* wides = solver->wides + constraint->wideStart;
		const b3BodyState* stateA =
			constraint->indexA == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexA;
		const b3BodyState* stateB =
			constraint->indexB == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexB;
		int index = side == 0 ? constraint->indexA : constraint->indexB;
		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		b3ComputeResiduals( constraint, wides, stateA, stateB );
		b3EvaluateRows( constraint, wides, false, impulses, stiffness );
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			const b3AvbdWide* wide = wides + ( j >> 2 );
			int lane = j & 3;
			b3Vec3 axis = { wide->axisX[lane], wide->axisY[lane], wide->axisZ[lane] };
			b3Vec3 moment = b3Cross( solver->arms[index], axis );
			if ( constraint->rotates[side] )
			{
				const float* x = side == 0 ? wide->angularAX : wide->angularBX;
				moment = b3Add( moment, (b3Vec3){ x[lane], x[4 + lane], x[8 + lane] } );
			}
			const float l[4] = { axis.x, axis.y, axis.z, 0.0f };
			const float w[4] = { moment.x, moment.y, moment.z, 0.0f };
			b3FloatW4 linearRow = b3LoadW4( l );
			b3FloatW4 angularRow = b3LoadW4( w );
			b3FloatW4 p = b3SplatW4( side == 0 ? -impulses[j] : impulses[j] );
			b3StoreW4( g, b3AddW4( b3LoadW4( g ), b3MulW4( p, linearRow ) ) );
			b3StoreW4( g + 4, b3AddW4( b3LoadW4( g + 4 ), b3MulW4( p, angularRow ) ) );
			if ( stiffness[j] != 0.0f )
			{
				b3AddRow( columns, linearRow, angularRow, l, w, stiffness[j] );
			}
		}
	}
	b3StoreBlock( a, columns );

	float inverses[8];
	b3FactorBlock( a, inverses, n );
	b3SolveFactored( a, inverses, g, n );

	b3Vec3 dv = { g[0], g[1], g[2] };
	b3Vec3 dw = n == 6 ? (b3Vec3){ g[4], g[5], g[6] } : b3Vec3_zero;
	for ( int i = 0; i < group->bodyCount; ++i )
	{
		int index = indices[i];
		states[index].linearVelocity =
			b3Add( states[index].linearVelocity, b3Add( dv, b3Cross( dw, solver->arms[index] ) ) );
		if ( solver->bodies[index].rotates )
		{
			states[index].angularVelocity = b3Add( states[index].angularVelocity, dw );
		}
	}
}

B3_FORCE_INLINE void b3MarkDirty( b3GroupFactor* factor, const int* slot )
{
	for ( int side = 0; side < 2; ++side )
	{
		if ( slot[side] != B3_NULL_INDEX )
		{
			factor->dirty[slot[side]] = true;
		}
	}
}

// Put together the columns of the dirty nodes
static void b3AssembleGroup( const b3AvbdSolver* solver, b3GroupFactor* factor )
{
	const bool* dirty = factor->dirty;
	for ( int i = 0; i < factor->nodeCount; ++i )
	{
		if ( dirty[i] )
		{
			b3StartBlock( factor->diagonals[i], solver->bodies + factor->bodies[i] );
			int first = factor->columnStart[i];
			memset( factor->blocks + first, 0, ( factor->columnStart[i + 1] - first ) * sizeof( b3Matrix6 ) );
		}
	}

	for ( int i = 0; i < factor->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + factor->constraints[i];
		const b3AvbdWide* wides = solver->wides + constraint->wideStart;
		const int* slot = factor->slots + 3 * i;
		for ( int side = 0; side < 2; ++side )
		{
			if ( slot[side] != B3_NULL_INDEX && dirty[slot[side]] )
			{
				b3AddStiffness( factor->diagonals[slot[side]], constraint, wides, side, b3_keptStep );
			}
		}

		if ( slot[2] == B3_NULL_INDEX || dirty[b3MinInt( slot[0], slot[1] )] == false )
		{
			continue;
		}
		float ( *block )[8] = factor->blocks[slot[2] - factor->nodeCount];
		int rowSide = slot[0] > slot[1] ? 0 : 1;
		for ( int start = 0; start < constraint->rowCount; start += 4 )
		{
			const b3AvbdWide* w = wides + ( start >> 2 );
			b3SideRows down = b3GetSideRows( constraint, w, rowSide );
			b3SideRows across = b3GetSideRows( constraint, w, 1 - rowSide );
			int count = b3MinInt( 4, constraint->rowCount - start );
			for ( int j = 0; j < count; ++j )
			{
				b3FloatW4 k = b3SplatW4( w->stepStiffness[j] );
				if ( w->stepStiffness[j] == 0.0f )
				{
					continue;
				}
				float scale[8];
				b3StoreW4( scale, b3MulW4( k, down.linear[j] ) );
				b3StoreW4( scale + 4, b3MulW4( k, down.angular[j] ) );
				for ( int r = 0; r < 6; ++r )
				{
					if ( scale[B3_LANE( r )] == 0.0f )
					{
						continue;
					}
					b3FloatW4 s = b3SplatW4( scale[B3_LANE( r )] );
					b3StoreW4( block[r], b3SubW4( b3LoadW4( block[r] ), b3MulW4( s, across.linear[j] ) ) );
					b3StoreW4( block[r] + 4, b3SubW4( b3LoadW4( block[r] + 4 ), b3MulW4( s, across.angular[j] ) ) );
				}
			}
		}
	}
}

// Sum of six columns scaled by six numbers
B3_FORCE_INLINE b3FloatW4 b3CombineColumns( const b3Matrix6 columns, int part, const float* scale, int stride )
{
	b3FloatW4 sum = b3MulW4( b3LoadW4( columns[0] + part ), b3SplatW4( scale[0] ) );
	for ( int k = 1; k < 6; ++k )
	{
		sum = b3AddW4( sum, b3MulW4( b3LoadW4( columns[k] + part ),
									 b3SplatW4( scale[stride == 1 ? B3_LANE( k ) : k * stride] ) ) );
	}
	return sum;
}

// What blocks j and k of an eliminated column take from the block they share
static void b3ComputeUpdate( const b3GroupFactor* factor, int j, int k, b3Matrix6 out )
{
	if ( j == k )
	{
		for ( int c = 0; c < 6; ++c )
		{
			if ( c < 3 )
			{
				b3StoreW4( out[c], b3CombineColumns( factor->solved[j], 0, factor->blocks[j][c], 1 ) );
			}
			b3StoreW4( out[c] + 4, b3CombineColumns( factor->solved[j], 4, factor->blocks[j][c], 1 ) );
		}
		return;
	}
	for ( int r = 0; r < 6; ++r )
	{
		const float* scale = factor->solved[j][0] + B3_LANE( r );
		b3StoreW4( out[r], b3CombineColumns( factor->transposes[k], 0, scale, 8 ) );
		b3StoreW4( out[r] + 4, b3CombineColumns( factor->transposes[k], 4, scale, 8 ) );
	}
}

static void b3ApplyUpdate( b3Matrix6 target, const b3Matrix6 update, bool diagonal )
{
	for ( int c = 0; c < 6; ++c )
	{
		if ( c < 3 || diagonal == false )
		{
			b3StoreW4( target[c], b3SubW4( b3LoadW4( target[c] ), b3LoadW4( update[c] ) ) );
		}
		b3StoreW4( target[c] + 4, b3SubW4( b3LoadW4( target[c] + 4 ), b3LoadW4( update[c] + 4 ) ) );
	}
}

// One exact block step over every body of a jointed group
static void b3StepGroupFactor( b3AvbdSolver* solver, b3BodyState* states, b3GroupFactor* factor, int step )
{
	int n = factor->nodeCount;
	bool* dirty = factor->dirty;

	for ( int i = 0; i < n; ++i )
	{
		int index = factor->bodies[i];
		b3StartRhs( factor->rhs[i], solver->bodies + index, states + index );
	}

	for ( int i = 0; i < factor->constraintCount; ++i )
	{
		b3AvbdConstraint* constraint = solver->constraints + factor->constraints[i];
		b3AvbdWide* wides = solver->wides + constraint->wideStart;
		const b3BodyState* stateA =
			constraint->indexA == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexA;
		const b3BodyState* stateB =
			constraint->indexB == B3_NULL_INDEX ? &b3_identityBodyState : states + constraint->indexB;
		const int* slot = factor->slots + 3 * i;

		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		b3ComputeResiduals( constraint, wides, stateA, stateB );
		constraint->fresh = false;
		b3CorrectLoad( constraint, wides, step );
		uint32_t clampMask = b3EvaluateRows( constraint, wides, true, impulses, stiffness );

		bool same = true;
		for ( int j = 0; j < constraint->rowCount; j += 4 )
		{
			same = same && b3SameW4( wides[j >> 2].stepStiffness, stiffness + j );
		}
		if ( same == false )
		{
			b3MarkDirty( factor, slot );
		}
		b3RecordStep( constraint, wides, clampMask, impulses, stiffness );

		if ( slot[0] != B3_NULL_INDEX )
		{
			b3AddImpulses( factor->rhs[slot[0]], constraint, wides, 0, impulses );
		}
		if ( slot[1] != B3_NULL_INDEX )
		{
			b3AddImpulses( factor->rhs[slot[1]], constraint, wides, 1, impulses );
		}
	}

	// A node that changes takes everything it is eliminated into with it
	bool anyDirty = false;
	for ( int i = 0; i < n; ++i )
	{
		if ( dirty[i] == false )
		{
			continue;
		}
		anyDirty = true;
		for ( int j = factor->columnStart[i]; j < factor->columnStart[i + 1]; ++j )
		{
			dirty[factor->rows[j]] = true;
		}
	}
	if ( anyDirty )
	{
		b3AssembleGroup( solver, factor );
	}

	for ( int i = 0; i < n; ++i )
	{
		int first = factor->columnStart[i];
		int end = factor->columnStart[i + 1];
		if ( dirty[i] )
		{
			b3FactorBlock( factor->diagonals[i], factor->inverses[i], 6 );
			for ( int j = first; j < end; ++j )
			{
				b3TransposeBlock( factor->blocks[j], factor->transposes[j] );
				b3SolveFactoredBlock( factor->diagonals[i], factor->inverses[i], factor->transposes[j],
									  factor->solved[j] );
			}
		}

		for ( int j = first; j < end; ++j )
		{
			float* g = factor->rhs[factor->rows[j]];
			b3StoreW4( g, b3SubW4( b3LoadW4( g ), b3CombineColumns( factor->solved[j], 0, factor->rhs[i], 1 ) ) );
			b3StoreW4( g + 4,
					   b3SubW4( b3LoadW4( g + 4 ), b3CombineColumns( factor->solved[j], 4, factor->rhs[i], 1 ) ) );
		}

		int t = factor->targetStart[i];
		for ( int j = first; j < end && anyDirty; ++j )
		{
			for ( int k = first; k <= j; ++k, ++t )
			{
				if ( dirty[factor->rows[k]] == false )
				{
					continue;
				}
				b3Matrix6 local;
				float ( *update )[8] = factor->updates != NULL ? factor->updates[t] : local;
				if ( dirty[i] || factor->updates == NULL )
				{
					b3ComputeUpdate( factor, j, k, update );
				}
				int target = factor->targets[t];
				b3ApplyUpdate( target < n ? factor->diagonals[target] : factor->blocks[target - n], update,
							   target < n );
			}
		}
	}

	for ( int i = n - 1; i >= 0; --i )
	{
		float* x = factor->rhs[i];
		b3FloatW4 linear = b3LoadW4( x );
		b3FloatW4 angular = b3LoadW4( x + 4 );
		for ( int j = factor->columnStart[i]; j < factor->columnStart[i + 1]; ++j )
		{
			const float ( *b )[8] = (const float ( * )[8])factor->blocks[j];
			const float* y = factor->rhs[factor->rows[j]];
			for ( int r = 0; r < 6; ++r )
			{
				b3FloatW4 s = b3SplatW4( y[B3_LANE( r )] );
				linear = b3SubW4( linear, b3MulW4( b3LoadW4( b[r] ), s ) );
				angular = b3SubW4( angular, b3MulW4( b3LoadW4( b[r] + 4 ), s ) );
			}
		}
		b3StoreW4( x, linear );
		b3StoreW4( x + 4, angular );
		b3SolveFactored( factor->diagonals[i], factor->inverses[i], x, 6 );
		b3ApplyStep( states + factor->bodies[i], solver->bodies + factor->bodies[i], x );
	}

	if ( anyDirty )
	{
		memset( dirty, 0, n * sizeof( bool ) );
	}
}

static void b3SolveGroupFactor( b3AvbdSolver* solver, b3BodyState* states, const b3AvbdGroup* group )
{
	b3GroupFactor* factor = group->factor;
	for ( int step = 0; step < B3_AVBD_MAX_LIMIT_STEPS; ++step )
	{
		b3StepGroupFactor( solver, states, factor, step );
		bool changed = false;
		for ( int i = 0; i < factor->constraintCount && step + 1 < B3_AVBD_MAX_LIMIT_STEPS && changed == false; ++i )
		{
			changed = b3IsSettled( solver, states, factor->constraints[i] ) == false;
		}
		if ( changed == false )
		{
			break;
		}
	}
}

static void b3UpdateMultipliers( b3AvbdSolver* solver, b3BodyState* states, const b3AvbdPart* part )
{
	const int* indices = solver->partConstraints + part->constraintStart;
	for ( int i = 0; i < part->constraintCount; ++i )
	{
		b3UpdateMultiplier( solver, states, solver->constraints + indices[i] );
	}
}

// Guest joints act on the velocity directly. What they add is an external impulse to the block solve.
static void b3RunGuestJoints( b3AvbdSolver* solver, b3StepContext* context, const b3AvbdPart* part, bool warmStart,
							  bool useBias )
{
	const int* guests = solver->partGuests + part->guestStart;
	for ( int i = 0; i < part->guestCount; ++i )
	{
		b3JointSim* joint = solver->guestJoints[guests[i]];
		int indices[2];
		b3GetJointBodies( joint, indices + 0, indices + 1 );
		b3Vec3 v[2] = { 0 }, w[2] = { 0 };
		for ( int j = 0; j < 2; ++j )
		{
			if ( indices[j] != B3_NULL_INDEX )
			{
				v[j] = context->states[indices[j]].linearVelocity;
				w[j] = context->states[indices[j]].angularVelocity;
			}
		}

		if ( warmStart )
		{
			b3WarmStartJoint( joint, context );
		}
		else
		{
			b3SolveJoint( joint, context, useBias );
		}

		for ( int j = 0; j < 2; ++j )
		{
			if ( indices[j] != B3_NULL_INDEX )
			{
				b3AvbdBody* body = solver->bodies + indices[j];
				const b3BodyState* state = context->states + indices[j];
				body->linearTarget = b3Add( body->linearTarget, b3Sub( state->linearVelocity, v[j] ) );
				body->angularTarget = b3Add( body->angularTarget, b3Sub( state->angularVelocity, w[j] ) );
			}
		}
	}
}

// First guess. The target for a falling body, the old velocity for one whose impulses already hold it up, so that
// something at rest starts on the answer and stays there.
static void b3GuessVelocities( b3AvbdSolver* solver, b3StepContext* context, const b3AvbdPart* part )
{
	b3BodyState* states = context->states;
	const int* indices = solver->partBodies + part->bodyStart;
	for ( int k = 0; k < part->bodyCount; ++k )
	{
		int i = indices[k];
		const b3AvbdBody* body = solver->bodies + i;
		if ( body->refCount == 0 )
		{
			continue;
		}

		b3Vec3 dv = b3Sub( body->linearTarget, body->linearStart );
		b3Vec3 dw = b3Sub( body->angularTarget, body->angularStart );
		float energy = body->mass * b3Dot( dv, dv ) + b3Dot( dw, b3MulMV( body->inertia, dw ) );
		if ( energy <= FLT_MIN )
		{
			continue;
		}

		float work = 0.0f;
		const int* refs = solver->refs + body->refStart;
		for ( int j = 0; j < body->refCount; ++j )
		{
			int side = refs[j] & 1;
			const b3AvbdConstraint* constraint = solver->constraints + ( refs[j] >> 1 );
			const b3AvbdWide* wides = solver->wides + constraint->wideStart;
			for ( int r = 0; r < constraint->rowCount; r += 4 )
			{
				const b3AvbdWide* w = wides + ( r >> 2 );
				const float* angular = side == 0 ? w->angularAX : w->angularBX;
				b3FloatW4 rate =
					b3AddW4( b3DotRowsW4( w->axisX, b3SplatW4( dv.x ), b3SplatW4( dv.y ), b3SplatW4( dv.z ) ),
							 b3DotRowsW4( angular, b3SplatW4( dw.x ), b3SplatW4( dw.y ), b3SplatW4( dw.z ) ) );
				float rowWork[4];
				b3StoreW4( rowWork, b3MulW4( b3LoadW4( w->impulse ), rate ) );
				int count = b3MinInt( 4, constraint->rowCount - r );
				for ( int m = 0; m < count; ++m )
				{
					work += side == 0 ? rowWork[m] : -rowWork[m];
				}
			}
		}

		float held = b3ClampFloat( work / energy, 0.0f, 1.0f );
		states[i].linearVelocity = b3MulSub( body->linearTarget, held, dv );
		states[i].angularVelocity = b3MulSub( body->angularTarget, held, dw );
	}
}

typedef enum b3AvbdPass
{
	b3_avbdSolvePass,
	b3_avbdRelaxPass,
	b3_avbdRestitutionPass,
} b3AvbdPass;

static void b3AvbdIterate( b3AvbdSolver* solver, b3StepContext* context, const b3AvbdPart* part, int iterations,
						   b3AvbdPass pass )
{
	bool useBias = pass == b3_avbdSolvePass;
	const int* bodies = solver->partBodies + part->bodyStart;
	const int* groups = solver->partGroups + part->groupStart;
	for ( int iteration = 0; iteration < iterations; ++iteration )
	{
		if ( pass != b3_avbdRestitutionPass )
		{
			b3RunGuestJoints( solver, context, part, false, useBias );
			const int* constraints = solver->partConstraints + part->constraintStart;
			for ( int i = 0; i < part->constraintCount && part->guestCount > 0; ++i )
			{
				solver->constraints[constraints[i]].fresh = false;
			}
		}

		// Alternate direction so error travels both ways along a chain and no side of a machine is favored
		bool reverse = ( iteration & 1 ) != ( useBias ? 0 : 1 );
		for ( int i = 0; i < part->bodyCount; ++i )
		{
			int index = bodies[reverse ? part->bodyCount - 1 - i : i];
			int groupIndex = solver->bodies[index].group;
			if ( groupIndex == B3_NULL_INDEX || solver->groups[groupIndex].factor == NULL )
			{
				b3SolveBody( solver, context->states, index );
			}
			else if ( solver->groupBodies[solver->groups[groupIndex].bodyStart] == index )
			{
				b3SolveGroupFactor( solver, context->states, solver->groups + groupIndex );
			}
		}
		for ( int i = 0; i < part->groupCount; ++i )
		{
			if ( solver->groups[groups[i]].factor == NULL )
			{
				b3SolveGroup( solver, context->states, solver->groups + groups[i] );
			}
		}
		b3UpdateMultipliers( solver, context->states, part );
	}
}

void b3AvbdCheckJointThresholds( b3AvbdSolver* solver, b3StepContext* context )
{
	b3BitSet* bits = &context->world->taskContexts.data[0].jointStateBitSet;
	for ( int pass = 0; pass < 2; ++pass )
	{
		b3JointSim** joints = pass == 0 ? solver->joints : solver->guestJoints;
		int count = pass == 0 ? solver->jointCount : solver->guestCount;
		for ( int i = 0; i < count; ++i )
		{
			b3JointSim* joint = joints[i];
			if ( joint->forceThreshold == FLT_MAX && joint->torqueThreshold == FLT_MAX )
			{
				continue;
			}
			float force, torque;
			b3GetJointReaction( context->world, joint, context->inv_h, &force, &torque );
			if ( force >= joint->forceThreshold || torque >= joint->torqueThreshold )
			{
				b3SetBit( bits, joint->jointId );
			}
		}
	}
}

static void b3StoreRowImpulses( b3AvbdSolver* solver, const b3AvbdPart* part )
{
	const int* indices = solver->partConstraints + part->constraintStart;
	for ( int i = 0; i < part->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + indices[i];
		const b3AvbdRow* rows = solver->rows + constraint->rowStart;
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			*rows[j].store = solver->wides[constraint->wideStart + ( j >> 2 )].impulse[j & 3];
		}
	}
}

void b3AvbdBeginSubstep( b3AvbdSolver* solver, b3StepContext* context, int startIndex, int endIndex )
{
	for ( int i = startIndex; i < endIndex; ++i )
	{
		solver->bodies[i].linearStart = context->states[i].linearVelocity;
		solver->bodies[i].angularStart = context->states[i].angularVelocity;
	}
}

// A body that is not free may be shared with another part, and has no factor
static void b3ForgetFactor( b3AvbdSolver* solver, int bodyIndex )
{
	if ( b3IsFree( solver, bodyIndex ) )
	{
		solver->bodies[bodyIndex].factored = false;
	}
}

void b3AvbdSolvePart( b3AvbdSolver* solver, b3StepContext* context, int partIndex )
{
	const b3AvbdPart* part = solver->parts + partIndex;
	b3BodyState* states = context->states;
	b3BodyState dummyState = b3_identityBodyState;

	const int* bodies = solver->partBodies + part->bodyStart;
	for ( int k = 0; k < part->bodyCount; ++k )
	{
		int i = bodies[k];
		solver->bodies[i].linearTarget = states[i].linearVelocity;
		solver->bodies[i].angularTarget = states[i].angularVelocity;
	}

	float contactSpeed = context->world->contactSpeed;
	int rowStart = part->jointRowStart;
	int wideStart = part->jointWideStart;
	const int* constraints = solver->partConstraints + part->constraintStart;
	for ( int k = 0; k < part->constraintCount; ++k )
	{
		b3AvbdConstraint* constraint = solver->constraints + constraints[k];
		b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		if ( constraint->joint != NULL )
		{
			constraint->rowStart = rowStart;
			constraint->wideStart = wideStart;
			constraint->rowCount =
				b3BuildJointRows( context, constraint->joint, stateA, stateB, solver->rows + rowStart );
			rowStart += constraint->rowCount;
			wideStart += B3_AVBD_WIDE_COUNT( constraint->rowCount );
			b3PackRows( solver, constraint );
			b3ForgetFactor( solver, constraint->indexA );
			b3ForgetFactor( solver, constraint->indexB );
		}
		else
		{
			b3AvbdWide* wides = solver->wides + constraint->wideStart;
			b3UpdateContactBias( constraint, wides, stateA, stateB, context->inv_h, contactSpeed, true );
			constraint->fresh = false;
			for ( int j = 0; j < constraint->rowCount; j += 4 )
			{
				float* lambda = wides[j >> 2].lambda;
				b3StoreW4( lambda, b3MulW4( b3LoadW4( lambda ), b3SplatW4( 1.0f - B3_AVBD_CONTACT_FADE ) ) );
			}
		}
	}

	const int* groups = solver->partGroups + part->groupStart;
	for ( int k = 0; k < part->groupCount; ++k )
	{
		b3GroupFactor* factor = solver->groups[groups[k]].factor;
		for ( int j = 0; factor != NULL && j < factor->constraintCount; ++j )
		{
			if ( solver->constraints[factor->constraints[j]].joint != NULL )
			{
				b3MarkDirty( factor, factor->slots + 3 * j );
			}
		}
		b3UpdateGroupArms( solver, context, groups[k] );
	}
	b3RunGuestJoints( solver, context, part, true, true );

	// Start from the velocity the previous impulses would give
	if ( context->enableWarmStarting )
	{
		b3GuessVelocities( solver, context, part );
	}

	b3AvbdIterate( solver, context, part, B3_AVBD_ITERATIONS, b3_avbdSolvePass );
	b3StoreRowImpulses( solver, part );
}

void b3AvbdRelaxPart( b3AvbdSolver* solver, b3StepContext* context, int partIndex )
{
	const b3AvbdPart* part = solver->parts + partIndex;
	b3BodyState* states = context->states;
	b3BodyState dummyState = b3_identityBodyState;

	const int* constraints = solver->partConstraints + part->constraintStart;
	for ( int k = 0; k < part->constraintCount; ++k )
	{
		b3AvbdConstraint* constraint = solver->constraints + constraints[k];
		b3AvbdWide* wides = solver->wides + constraint->wideStart;
		b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		constraint->fresh = false;
		if ( constraint->joint == NULL )
		{
			b3UpdateContactBias( constraint, wides, stateA, stateB, context->inv_h, 0.0f, false );
			continue;
		}
		for ( int j = 0; j < constraint->rowCount; j += 4 )
		{
			b3StoreW4( wides[j >> 2].bias, b3LoadW4( wides[j >> 2].relaxBias ) );
		}
	}

	b3AvbdIterate( solver, context, part, B3_AVBD_RELAX_ITERATIONS, b3_avbdRelaxPass );

	b3StoreRowImpulses( solver, part );

	// Totals over the step, for events and force queries
	for ( int k = 0; k < part->constraintCount; ++k )
	{
		const b3AvbdConstraint* constraint = solver->constraints + constraints[k];
		b3ManifoldConstraint* m = constraint->manifold;
		if ( m == NULL )
		{
			continue;
		}
		float sum = 0.0f;
		for ( int j = 0; j < m->pointCount; ++j )
		{
			m->points[j].totalNormalImpulse += m->points[j].normalImpulse;
			sum += m->points[j].normalImpulse;
		}
		b3Vec3 applied = b3Blend2( m->frictionImpulse.x, m->tangent1, m->frictionImpulse.y, m->tangent2 );
		m->stepImpulse = b3Add( m->stepImpulse, b3MulAdd( applied, sum, m->normal ) );
	}
}

// Bounces are one more solve, for the change in velocity they cause. Joints and resting contacts take part, so an
// impact travels through a machine or a stack within the step.
static void b3AvbdApplyRestitution( b3AvbdSolver* solver, b3StepContext* context )
{
	b3BodyState* states = context->states;
	b3BodyState dummyState = b3_identityBodyState;
	float threshold = context->world->restitutionThreshold;

	for ( int i = 0; i < solver->bodyCount; ++i )
	{
		solver->bodies[i].linearTarget = states[i].linearVelocity;
		solver->bodies[i].angularTarget = states[i].angularVelocity;
	}

	bool armed = false;
	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		b3AvbdConstraint* constraint = solver->constraints + i;
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		b3AvbdWide* wides = solver->wides + constraint->wideStart;
		const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		b3Vec3 v = b3Sub( stateB->linearVelocity, stateA->linearVelocity );
		if ( constraint->manifold != NULL )
		{
			b3UpdateContactBias( constraint, wides, stateA, stateB, context->inv_h, 0.0f, false );
		}

		constraint->fresh = false;
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			b3AvbdRow* row = rows + j;
			b3AvbdWide* w = wides + ( j >> 2 );
			int lane = j & 3;
			w->lambda[lane] = 0.0f;
			w->impulse[lane] = 0.0f;
			w->step[lane] = row->soft ? 0.0f : 1.0f;

			float speed = b3Dot( row->axis, v ) + b3Dot( row->angularB, stateB->angularVelocity ) -
						  b3Dot( row->angularA, stateA->angularVelocity );
			if ( row->type == b3_avbdNormal )
			{
				b3ManifoldConstraintPoint* cp = constraint->manifold->points + j;
				float restitution = constraint->contact->restitution;

				// The total is zero for speculative points
				float compression = cp->totalNormalImpulse;
				w->penalty[lane] = B3_AVBD_RESTITUTION_PENALTY * w->mass[lane];
				if ( restitution > 0.0f && cp->relativeVelocity < -threshold && compression > 0.0f )
				{
					// Poisson restitution. Never give back more than the share that was taken, so energy can not grow.
					float approach = b3MaxFloat( -w->mass[lane] * speed, 0.0f );
					row->type = b3_avbdBox;
					w->bias[lane] = restitution * cp->relativeVelocity;
					row->lower = 0.0f;
					row->upper = FLT_MAX;
					row->cap = restitution * ( compression + approach ) + approach;
					armed = true;
				}
			}
			else if ( row->soft || row->type != b3_avbdBox || row->lower != -FLT_MAX || row->upper != FLT_MAX )
			{
				// Friction, springs, motors and limits sit this out
				w->penalty[lane] = 0.0f;
			}
			else
			{
				w->bias[lane] = -speed;
			}
		}
		b3PackLimits( constraint, rows, wides );
	}

	if ( armed == false )
	{
		return;
	}

	// Solve without the caps, then pin whatever went over its cap and let the rest adjust. Clamping inside the solve
	// would flip between bouncing fully and not at all.
	for ( int pass = 0; pass <= context->world->restitutionIterations; ++pass )
	{
		for ( int p = 0; p < solver->partCount; ++p )
		{
			b3AvbdIterate( solver, context, solver->parts + p, 1, b3_avbdRestitutionPass );
		}
		for ( int i = 0; i < solver->constraintCount; ++i )
		{
			const b3AvbdConstraint* constraint = solver->constraints + i;
			b3AvbdRow* rows = solver->rows + constraint->rowStart;
			for ( int j = 0; j < constraint->rowCount; ++j )
			{
				b3AvbdWide* w = solver->wides + constraint->wideStart + ( j >> 2 );
				if ( rows[j].cap > 0.0f && w->impulse[j & 3] > rows[j].cap )
				{
					w->lower[j & 3] = w->upper[j & 3] = w->lambda[j & 3] = rows[j].cap;
					w->penalty[j & 3] = 0.0f;
				}
			}
		}
	}
	for ( int p = 0; p < solver->partCount; ++p )
	{
		b3AvbdIterate( solver, context, solver->parts + p, 1, b3_avbdRestitutionPass );
	}

	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
		b3ManifoldConstraint* m = constraint->manifold;
		for ( int j = 0; m != NULL && j < m->pointCount; ++j )
		{
			float impulse = solver->wides[constraint->wideStart + ( j >> 2 )].impulse[j & 3];
			m->points[j].normalImpulse += impulse;
			m->points[j].totalNormalImpulse += impulse;
			m->points[j].restitutionImpulse += impulse;
			m->stepImpulse = b3MulAdd( m->stepImpulse, impulse, m->normal );
		}
	}
}

void b3AvbdFinish( b3AvbdSolver* solver, b3StepContext* context )
{
	if ( context->world->restitutionIterations > 0 && b3AtomicLoadInt( &context->anyRestitution ) != 0 )
	{
		b3AvbdApplyRestitution( solver, context );
	}

	b3StoreContactImpulses( context, solver->contacts, solver->contactCount );

	for ( int i = 0; i < solver->groupCount; ++i )
	{
		b3GroupFactor* factor = solver->groups[i].factor;
		if ( factor != NULL )
		{
			b3Free( factor, factor->byteCount );
		}
	}
	b3Free( solver->partMemory, solver->partByteCount );
}
