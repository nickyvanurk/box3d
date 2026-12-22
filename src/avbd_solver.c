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
#include "solver_set.h"

#include <float.h>
#include <limits.h>
#include <string.h>

#define B3_AVBD_MAX_JOINT_ROWS 16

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

typedef struct b3AvbdRow
{
	// The residual is dot(axis, vB - vA) + dot(angularB, wB) - dot(angularA, wA) + bias
	b3Vec3 axis;
	b3Vec3 angularA;
	b3Vec3 angularB;
	float bias;

	// The bias once positions have moved: without the error correction, which must not stay in the velocity
	float relaxBias;

	// Multiplier. Stays zero for springs, which have a finite penalty and nothing left to take up.
	float lambda;

	// Penalty, in mass units
	float penalty;
	float lower, upper;
	float mass;
	float leverArm;

	float step;

	// Impulse applied by this row in the latest evaluation
	float impulse;

	// Where the impulse is kept between steps
	float* store;

	uint8_t type;
	uint8_t span;
	bool soft;

	// What the latest primal step assumed: an impulse, and how it answers to a change of the residual
	float stepResidual;
	float stepImpulse;
	float stepStiffness;

	// Largest impulse a bounce may have, zero for every other row
	float cap;
} b3AvbdRow;

typedef struct b3AvbdConstraint
{
	int indexA;
	int indexB;
	int rowStart;
	int rowCount;
	float friction;
	float rollingResistance;

	// One of these is set
	b3JointSim* joint;
	b3ContactConstraint* contact;
	b3ManifoldConstraint* manifold;

	// Some row was at a limit in the latest primal step
	bool clamped;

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
} b3AvbdBody;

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

	// 6x6, lower triangle valid on the diagonal
	float ( *blocks )[6][6];
	float ( *rhs )[6];
} b3GroupFactor;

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

	b3AvbdBody* bodies;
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
	int rowCapacity = manifoldCount * ( B3_MAX_MANIFOLD_POINTS + 6 ) + jointCount * B3_AVBD_MAX_JOINT_ROWS;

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
#define B3_JOINT_BODIES( MEMBER )                                                                                                \
	*indexA = joint->MEMBER.indexA;                                                                                              \
	*indexB = joint->MEMBER.indexB;                                                                                              \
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

static float b3GetRowMass( const b3JointSim* base, b3Vec3 axis, b3Vec3 angularA, b3Vec3 angularB )
{
	float k = ( base->invMassA + base->invMassB ) * b3Dot( axis, axis ) + b3Dot( angularA, b3MulMV( base->invIA, angularA ) ) +
			  b3Dot( angularB, b3MulMV( base->invIB, angularB ) );
	return k > 0.0f ? 1.0f / k : 0.0f;
}

static b3AvbdRow* b3PushRow( b3RowBuilder* b, b3Vec3 axis, b3Vec3 angularA, b3Vec3 angularB, float bias, float* store )
{
	B3_ASSERT( b->count < B3_AVBD_MAX_JOINT_ROWS );
	b3AvbdRow* row = b->rows + b->count;
	b->count += 1;

	float mass = b3GetRowMass( b->base, axis, angularA, angularB );
	*row = (b3AvbdRow){
		.axis = axis,
		.angularA = angularA,
		.angularB = angularB,
		.bias = bias,
		.relaxBias = bias,
		.lambda = *store,
		.penalty = B3_AVBD_JOINT_PENALTY * mass,
		.step = B3_AVBD_JOINT_DUAL_RATE,
		.lower = -FLT_MAX,
		.upper = FLT_MAX,
		.mass = mass,
		.impulse = *store,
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
	row->penalty = softness.impulseScale > 0.0f ? row->mass * softness.massScale / softness.impulseScale : 0.0f;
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

static void b3PushLimit( b3RowBuilder* b, b3Vec3 axis, bool linear, float lower, float upper, float value, float* lowerStore,
						 float* upperStore )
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
			b3PushLinearRow( b, perpY, b3Hard( b, b3Dot( perpY, d ) ) + b3Dot( perpY, b->curve ), &joint->perpImpulse.x )->relaxBias = 0.0f;
			b3PushLinearRow( b, perpZ, b3Hard( b, b3Dot( perpZ, d ) ) + b3Dot( perpZ, b->curve ), &joint->perpImpulse.y )->relaxBias = 0.0f;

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
				b3PushLimit( b, axis, true, joint->lowerTranslation, joint->upperTranslation, translation, &joint->lowerImpulse,
							 &joint->upperImpulse );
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
					b3PushLimit( b, jacobian, false, joint->lowerTwistAngle, joint->upperTwistAngle, b3GetTwistAngle( relQ ),
								 &joint->lowerTwistImpulse, &joint->upperTwistImpulse );
				}
				if ( joint->enableConeLimit )
				{
					joint->swingAxis = swingAxis;
					b3AvbdRow* row =
						b3PushAngularRow( b, b3Neg( swingAxis ), b3LimitBias( b, joint->coneAngle - b3GetSwingAngle( relQ ) ),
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
					b3PushLinearRow( b, b3_worldAxes[i], -( &joint->linearVelocity.x )[i], &joint->linearVelocityImpulse.x + i );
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
							 &joint->linearImpulse.x )->relaxBias = 0.0f;
			b3PushLinearRow( b, matrixA.cz, b3Hard( b, b3Dot( matrixA.cz, d ) ) + b3Dot( matrixA.cz, b->curve ),
							 &joint->linearImpulse.y )->relaxBias = 0.0f;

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

static void b3SetContactRow( b3AvbdRow* row, const b3ContactConstraint* contact, b3Vec3 axis, b3Vec3 angularA, b3Vec3 angularB,
							 float* store, b3AvbdRowType type, int span )
{
	float k = ( contact->invMassA + contact->invMassB ) * b3Dot( axis, axis ) +
			  b3Dot( angularA, b3MulMV( contact->invIA, angularA ) ) + b3Dot( angularB, b3MulMV( contact->invIB, angularB ) );
	float mass = k > 0.0f ? 1.0f / k : 0.0f;
	*row = (b3AvbdRow){
		.axis = axis,
		.angularA = angularA,
		.angularB = angularB,
		.lambda = *store,
		.penalty = B3_AVBD_SWEPT_PENALTY * mass,
		.step = B3_AVBD_SWEPT_DUAL_RATE,
		.upper = FLT_MAX,
		.mass = mass,
		.impulse = *store,
		.store = store,
		.type = (uint8_t)type,
		.span = (uint8_t)span,
	};
}

// The jacobians are fixed for the whole step, only the separations move
static int b3BuildContactRows( b3AvbdConstraint* constraint, b3AvbdRow* rows )
{
	b3ContactConstraint* contact = constraint->contact;
	b3ManifoldConstraint* m = constraint->manifold;
	int count = 0;

	for ( int i = 0; i < m->pointCount; ++i )
	{
		b3ManifoldConstraintPoint* cp = m->points + i;
		b3SetContactRow( rows + count, contact, m->normal, b3Cross( cp->rA, m->normal ), b3Cross( cp->rB, m->normal ),
						 &cp->normalImpulse, b3_avbdNormal, 1 );
		rows[count].leverArm = cp->leverArm;
		count += 1;
	}

	if ( constraint->friction > 0.0f )
	{
		b3SetContactRow( rows + count, contact, b3Vec3_zero, m->normal, m->normal, &m->twistImpulse, b3_avbdTwist, 1 );
		count += 1;

		b3SetContactRow( rows + count, contact, m->tangent1, b3Cross( m->centerA, m->tangent1 ),
						 b3Cross( m->centerB, m->tangent1 ), &m->frictionImpulse.x, b3_avbdFriction, 2 );
		rows[count].bias = -m->tangentVelocity1;
		count += 1;
		b3SetContactRow( rows + count, contact, m->tangent2, b3Cross( m->centerA, m->tangent2 ),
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
			b3SetContactRow( rows + count, contact, b3Vec3_zero, b3_worldAxes[i], b3_worldAxes[i], &m->rollingImpulse.x + i,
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

static void b3UpdateContactBias( const b3AvbdConstraint* constraint, b3AvbdRow* rows, const b3BodyState* stateA,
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
		rows[i].bias = s > 0.0f ? s * inv_h : ( useBias ? b3MaxFloat( rate * s, -contactSpeed ) : 0.0f );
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
	int blockBytes = ( n + blockCount ) * 36 * sizeof( float );
	char* memory = b3Alloc( headerBytes + intBytes + blockBytes + n * 6 * sizeof( float ) );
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
	factor->blocks = (float( * )[6][6])( memory + headerBytes + intBytes );
	factor->rhs = (float( * )[6])( memory + headerBytes + intBytes + blockBytes );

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

	factor->byteCount = headerBytes + intBytes + blockBytes + n * 6 * (int)sizeof( float );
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
			rows[j].penalty = B3_AVBD_CONTACT_PENALTY * rows[j].mass;
			rows[j].step = B3_AVBD_CONTACT_DUAL_RATE;
		}
	}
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
	int constraintCount = 0;

	for ( int i = 0; i < solver->jointCount; ++i )
	{
		b3JointSim* joint = solver->joints[i];
		b3PrepareJoint( joint, context );
		b3AvbdConstraint* constraint = solver->constraints + constraintCount++;
		*constraint = (b3AvbdConstraint){ .joint = joint, .rowStart = rowCount };
		b3GetJointBodies( joint, &constraint->indexA, &constraint->indexB );
		rowCount += B3_AVBD_MAX_JOINT_ROWS;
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
		}
	}
	solver->constraintCount = constraintCount;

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
	b3StiffenGroupContacts( solver );
}

// Impulse of every row at the current velocities. The stiffness is the penalty, or zero where a clamp has cut the
// row off from the velocity.
// Friction is limited by the load at these velocities, or by the load carried in the constraint.
static uint32_t b3EvaluateRows( const b3AvbdConstraint* constraint, const b3AvbdRow* rows, const b3BodyState* stateA,
								const b3BodyState* stateB, bool carriedLoad, float* impulses, float* stiffness )
{
	uint32_t clampMask = 0;
	b3Vec3 v = b3Sub( stateB->linearVelocity, stateA->linearVelocity );
	b3Vec3 wA = stateA->angularVelocity;
	b3Vec3 wB = stateB->angularVelocity;

	float normalSum = 0.0f;
	float twistSum = 0.0f;

	int count = constraint->rowCount;
	for ( int i = 0; i < count; )
	{
		const b3AvbdRow* row = rows + i;
		int span = row->span;
		float lengthSquared = 0.0f;
		for ( int j = 0; j < span; ++j )
		{
			const b3AvbdRow* r = row + j;
			float residual = b3Dot( r->axis, v ) + b3Dot( r->angularB, wB ) - b3Dot( r->angularA, wA ) + r->bias;
			float impulse = r->lambda - r->penalty * residual;
			impulses[i + j] = impulse;
			stiffness[i + j] = r->penalty;
			lengthSquared += impulse * impulse;
		}

		float radius = 0.0f;
		switch ( row->type )
		{
			case b3_avbdBox:
			{
				float p = b3ClampFloat( impulses[i], row->lower, row->upper );
				if ( p != impulses[i] )
				{
					// Secant stiffness. Cutting it to zero makes a motor at its limit flip from side to side.
					stiffness[i] *=  b3AbsFloat( p / impulses[i] );
					impulses[i] = p;
					clampMask |= 1u << i;
				}
				i += 1;
				continue;
			}

			case b3_avbdNormal:
				if ( impulses[i] < 0.0f )
				{
					impulses[i] = 0.0f;
					stiffness[i] = 0.0f;
					clampMask |= 1u << i;
				}
				normalSum += impulses[i];
				twistSum += row->leverArm * impulses[i];
				i += 1;
				continue;

			case b3_avbdBall:
				radius = row->upper;
				break;

			case b3_avbdTwist:
				radius = constraint->friction * ( carriedLoad ? constraint->twistLoad : twistSum );
				break;

			case b3_avbdFriction:
				radius = constraint->friction * ( carriedLoad ? constraint->normalLoad : normalSum );
				break;

			case b3_avbdRolling:
				radius = constraint->rollingResistance * ( carriedLoad ? constraint->normalLoad : normalSum );
				break;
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
		i += span;
	}

	return clampMask;
}

static float b3GetResidual( const b3AvbdRow* row, const b3BodyState* stateA, const b3BodyState* stateB )
{
	return b3Dot( row->axis, b3Sub( stateB->linearVelocity, stateA->linearVelocity ) ) +
		   b3Dot( row->angularB, stateB->angularVelocity ) - b3Dot( row->angularA, stateA->angularVelocity ) + row->bias;
}

// Friction at an edge can lift the edge it loads. Taking the load from the latest velocities then flips between full
// friction and no contact and never settles, so the load is corrected part of the way, at a rate found by the secant rule.
static void b3CorrectLoad( b3AvbdConstraint* constraint, const b3AvbdRow* rows, const b3BodyState* stateA,
						   const b3BodyState* stateB, int step )
{
	if ( constraint->manifold == NULL && constraint->contact == NULL )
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
	for ( int i = 0; i < constraint->rowCount; ++i )
	{
		if ( rows[i].type == b3_avbdNormal )
		{
			float impulse = b3MaxFloat( 0.0f, rows[i].lambda - rows[i].penalty * b3GetResidual( rows + i, stateA, stateB ) );
			normalSum += impulse;
			twistSum += rows[i].leverArm * impulse;
		}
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

static void b3RecordStep( b3AvbdConstraint* constraint, b3AvbdRow* rows, const b3BodyState* stateA, const b3BodyState* stateB,
						  uint32_t clampMask, const float* impulses, const float* stiffness )
{
	constraint->clamped = clampMask != 0;
	for ( int i = 0; i < constraint->rowCount; ++i )
	{
		rows[i].stepResidual = b3GetResidual( rows + i, stateA, stateB );
		rows[i].stepImpulse = impulses[i];
		rows[i].stepStiffness = stiffness[i];
	}
}

// Limits make the problem nonlinear. Compare the impulses the latest step acted with to the ones allowed at the velocity
// it arrived at. If they differ the step applied a force that does not exist and needs another.
static bool b3IsSettled( const b3AvbdSolver* solver, const b3BodyState* states, int constraintIndex )
{
	b3BodyState dummyState = b3_identityBodyState;
	const b3AvbdConstraint* constraint = solver->constraints + constraintIndex;
	const b3AvbdRow* rows = solver->rows + constraint->rowStart;
	const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
	const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
	float impulses[B3_AVBD_MAX_JOINT_ROWS];
	float stiffness[B3_AVBD_MAX_JOINT_ROWS];
	uint32_t clampMask = b3EvaluateRows( constraint, rows, stateA, stateB, false, impulses, stiffness );
	if ( clampMask == 0 && constraint->clamped == false )
	{
		return true;
	}

	float error = 0.0f;
	float total = 0.0f;
	for ( int i = 0; i < constraint->rowCount; ++i )
	{
		float change = b3GetResidual( rows + i, stateA, stateB ) - rows[i].stepResidual;
		float applied = rows[i].stepImpulse - rows[i].stepStiffness * change;
		error += b3AbsFloat( impulses[i] - applied );
		total += b3AbsFloat( impulses[i] );
	}
	return error <= B3_AVBD_LIMIT_TOLERANCE * total + FLT_EPSILON;
}

// Factor a symmetric positive definite matrix in place as LDL^T, lower triangle given. The diagonal is left inverted.
static void b3FactorSymmetric( float a[6][6], int n )
{
	float d[6];
	for ( int j = 0; j < n; ++j )
	{
		float work[6];
		float pivot = a[j][j];
		for ( int k = 0; k < j; ++k )
		{
			work[k] = a[j][k] * d[k];
			pivot -= a[j][k] * work[k];
		}
		d[j] = pivot;
		float inverse = pivot > 0.0f ? 1.0f / pivot : 0.0f;
		a[j][j] = inverse;
		for ( int i = j + 1; i < n; ++i )
		{
			float s = a[i][j];
			for ( int k = 0; k < j; ++k )
			{
				s -= a[i][k] * work[k];
			}
			a[i][j] = s * inverse;
		}
	}
}

static void b3SolveFactored( float a[6][6], float* b, int n )
{
	for ( int i = 1; i < n; ++i )
	{
		float s = b[i];
		for ( int k = 0; k < i; ++k )
		{
			s -= a[i][k] * b[k];
		}
		b[i] = s;
	}
	for ( int i = n - 1; i >= 0; --i )
	{
		float s = b[i] * a[i][i];
		for ( int k = i + 1; k < n; ++k )
		{
			s -= a[k][i] * b[k];
		}
		b[i] = s;
	}
}

static void b3SolveSymmetric( float a[6][6], float* b, int n )
{
	b3FactorSymmetric( a, n );
	b3SolveFactored( a, b, n );
}

static inline void b3AddRow( float a[6][6], float* g, int n, b3Vec3 linear, b3Vec3 angular, float p, float k )
{
	const float J[6] = { linear.x, linear.y, linear.z, angular.x, angular.y, angular.z };
	for ( int r = 0; r < n; ++r )
	{
		g[r] += p * J[r];
	}
	if ( k == 0.0f )
	{
		return;
	}
	for ( int r = 0; r < n; ++r )
	{
		float kJ = k * J[r];
		for ( int c = 0; c <= r; ++c )
		{
			a[r][c] += kJ * J[c];
		}
	}
}

static void b3StepBody( b3AvbdSolver* solver, b3BodyState* states, int bodyIndex, int step )
{
	const b3AvbdBody* body = solver->bodies + bodyIndex;
	if ( body->refCount == 0 )
	{
		return;
	}

	b3BodyState dummyState = b3_identityBodyState;
	b3BodyState* state = states + bodyIndex;

	float a[6][6] = { 0 };
	float m = body->mass;
	a[0][0] = m;
	a[1][1] = m;
	a[2][2] = m;

	b3Vec3 dv = b3Sub( body->linearTarget, state->linearVelocity );
	float g[6] = { m * dv.x, m * dv.y, m * dv.z, 0.0f, 0.0f, 0.0f };
	int n = 3;

	if ( body->rotates )
	{
		n = 6;
		b3Vec3 dw = b3MulMV( body->inertia, b3Sub( body->angularTarget, state->angularVelocity ) );
		g[3] = dw.x;
		g[4] = dw.y;
		g[5] = dw.z;
		a[3][3] = body->inertia.cx.x;
		a[4][3] = body->inertia.cx.y;
		a[5][3] = body->inertia.cx.z;
		a[4][4] = body->inertia.cy.y;
		a[5][4] = body->inertia.cy.z;
		a[5][5] = body->inertia.cz.z;
	}

	const int* refs = solver->refs + body->refStart;
	for ( int i = 0; i < body->refCount; ++i )
	{
		int side = refs[i] & 1;
		b3AvbdConstraint* constraint = solver->constraints + ( refs[i] >> 1 );
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;

		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		if ( body->swept == false )
		{
			b3CorrectLoad( constraint, rows, stateA, stateB, step );
		}
		uint32_t clampMask = b3EvaluateRows( constraint, rows, stateA, stateB, body->swept == false, impulses, stiffness );
		b3RecordStep( constraint, rows, stateA, stateB, clampMask, impulses, stiffness );

		float sign = side == 0 ? -1.0f : 1.0f;
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			const b3AvbdRow* row = rows + j;
			b3Vec3 angular = side == 0 ? row->angularA : row->angularB;
			b3AddRow( a, g, n, row->axis, angular, sign * impulses[j], stiffness[j] );
		}
	}

	b3SolveSymmetric( a, g, n );

	state->linearVelocity = b3Add( state->linearVelocity, (b3Vec3){ g[0], g[1], g[2] } );
	if ( n == 6 )
	{
		state->angularVelocity = b3Add( state->angularVelocity, (b3Vec3){ g[3], g[4], g[5] } );
	}
}

static void b3SolveBody( b3AvbdSolver* solver, b3BodyState* states, int bodyIndex )
{
	const b3AvbdBody* body = solver->bodies + bodyIndex;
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
			return;
		}
	}
}

static void b3UpdateGroupArms( b3AvbdSolver* solver, b3StepContext* context )
{
	for ( int i = 0; i < solver->groupCount; ++i )
	{
		b3AvbdGroup* group = solver->groups + i;
		const int* indices = solver->groupBodies + group->bodyStart;
		b3Pos origin = context->sims[indices[0]].center;
		b3Vec3 center = b3Vec3_zero;
		float mass = 0.0f;
		for ( int j = 0; j < group->bodyCount; ++j )
		{
			int index = indices[j];
			b3Vec3 arm =
				b3Add( b3SubPos( context->sims[index].center, origin ), context->states[index].deltaPosition );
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
}

// Move a whole jointed group as one rigid body. Its joints do not feel it, so only outside forces matter.
static void b3SolveGroup( b3AvbdSolver* solver, b3BodyState* states, const b3AvbdGroup* group )
{
	b3BodyState dummyState = b3_identityBodyState;
	float a[6][6] = { 0 };
	float g[6] = { 0 };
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
		a[3][3] += m * ( r.y * r.y + r.z * r.z );
		a[4][4] += m * ( r.x * r.x + r.z * r.z );
		a[5][5] += m * ( r.x * r.x + r.y * r.y );
		a[4][3] -= m * r.x * r.y;
		a[5][3] -= m * r.x * r.z;
		a[5][4] -= m * r.y * r.z;
		if ( body->rotates )
		{
			b3Vec3 dw = b3Sub( body->angularTarget, states[index].angularVelocity );
			angular = b3Add( angular, b3MulMV( body->inertia, dw ) );
			a[3][3] += body->inertia.cx.x;
			a[4][3] += body->inertia.cx.y;
			a[5][3] += body->inertia.cx.z;
			a[4][4] += body->inertia.cy.y;
			a[5][4] += body->inertia.cy.z;
			a[5][5] += body->inertia.cz.z;
		}
	}
	g[0] = linear.x;
	g[1] = linear.y;
	g[2] = linear.z;
	g[3] = angular.x;
	g[4] = angular.y;
	g[5] = angular.z;

	const int* refs = solver->groupRefs + group->refStart;
	for ( int i = 0; i < group->refCount; ++i )
	{
		int side = refs[i] & 1;
		const b3AvbdConstraint* constraint = solver->constraints + ( refs[i] >> 1 );
		const b3AvbdRow* rows = solver->rows + constraint->rowStart;
		const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		int index = side == 0 ? constraint->indexA : constraint->indexB;
		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		b3EvaluateRows( constraint, rows, stateA, stateB, false, impulses, stiffness );
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			b3Vec3 axis = rows[j].axis;
			b3Vec3 moment = b3Cross( solver->arms[index], axis );
			if ( solver->bodies[index].rotates )
			{
				moment = b3Add( moment, side == 0 ? rows[j].angularA : rows[j].angularB );
			}
			b3AddRow( a, g, n, axis, moment, side == 0 ? -impulses[j] : impulses[j], stiffness[j] );
		}
	}

	b3SolveSymmetric( a, g, n );

	b3Vec3 dv = { g[0], g[1], g[2] };
	b3Vec3 dw = n == 6 ? (b3Vec3){ g[3], g[4], g[5] } : b3Vec3_zero;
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

// One exact block step over every body of a jointed group
static void b3StepGroupFactor( b3AvbdSolver* solver, b3BodyState* states, b3GroupFactor* factor, int step )
{
	b3BodyState dummyState = b3_identityBodyState;
	int n = factor->nodeCount;
	memset( factor->blocks, 0, ( n + factor->blockCount ) * 36 * sizeof( float ) );

	for ( int i = 0; i < n; ++i )
	{
		int index = factor->bodies[i];
		const b3AvbdBody* body = solver->bodies + index;
		float( *a )[6] = factor->blocks[i];
		float* g = factor->rhs[i];
		float m = body->mass;
		b3Vec3 dv = b3Sub( body->linearTarget, states[index].linearVelocity );
		a[0][0] = a[1][1] = a[2][2] = m;
		g[0] = m * dv.x;
		g[1] = m * dv.y;
		g[2] = m * dv.z;
		if ( body->rotates )
		{
			b3Vec3 dw = b3MulMV( body->inertia, b3Sub( body->angularTarget, states[index].angularVelocity ) );
			g[3] = dw.x;
			g[4] = dw.y;
			g[5] = dw.z;
			a[3][3] = body->inertia.cx.x;
			a[4][3] = body->inertia.cx.y;
			a[5][3] = body->inertia.cx.z;
			a[4][4] = body->inertia.cy.y;
			a[5][4] = body->inertia.cy.z;
			a[5][5] = body->inertia.cz.z;
		}
		else
		{
			a[3][3] = a[4][4] = a[5][5] = 1.0f;
			g[3] = g[4] = g[5] = 0.0f;
		}
	}

	for ( int i = 0; i < factor->constraintCount; ++i )
	{
		b3AvbdConstraint* constraint = solver->constraints + factor->constraints[i];
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		const int* slot = factor->slots + 3 * i;
		bool rotatesA = slot[0] != B3_NULL_INDEX && solver->bodies[constraint->indexA].rotates;
		bool rotatesB = slot[1] != B3_NULL_INDEX && solver->bodies[constraint->indexB].rotates;

		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		b3CorrectLoad( constraint, rows, stateA, stateB, step );
		uint32_t clampMask = b3EvaluateRows( constraint, rows, stateA, stateB, true, impulses, stiffness );
		b3RecordStep( constraint, rows, stateA, stateB, clampMask, impulses, stiffness );

		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			const b3AvbdRow* row = rows + j;
			b3Vec3 angularA = rotatesA ? row->angularA : b3Vec3_zero;
			b3Vec3 angularB = rotatesB ? row->angularB : b3Vec3_zero;
			if ( slot[0] != B3_NULL_INDEX )
			{
				b3AddRow( factor->blocks[slot[0]], factor->rhs[slot[0]], 6, row->axis, angularA, -impulses[j], stiffness[j] );
			}
			if ( slot[1] != B3_NULL_INDEX )
			{
				b3AddRow( factor->blocks[slot[1]], factor->rhs[slot[1]], 6, row->axis, angularB, impulses[j], stiffness[j] );
			}
			if ( slot[2] != B3_NULL_INDEX && stiffness[j] != 0.0f )
			{
				const float JA[6] = { row->axis.x, row->axis.y, row->axis.z, angularA.x, angularA.y, angularA.z };
				const float JB[6] = { row->axis.x, row->axis.y, row->axis.z, angularB.x, angularB.y, angularB.z };
				const float* JR = slot[0] > slot[1] ? JA : JB;
				const float* JC = slot[0] > slot[1] ? JB : JA;
				float( *block )[6] = factor->blocks[slot[2]];
				for ( int r = 0; r < 6; ++r )
				{
					float kJ = stiffness[j] * JR[r];
					for ( int c = 0; c < 6; ++c )
					{
						block[r][c] -= kJ * JC[c];
					}
				}
			}
		}
	}

	for ( int i = 0; i < n; ++i )
	{
		float( *d )[6] = factor->blocks[i];
		b3FactorSymmetric( d, 6 );

		int first = factor->columnStart[i];
		int end = factor->columnStart[i + 1];
		const int* target = factor->targets + factor->targetStart[i];
		for ( int j = first; j < end; ++j )
		{
			float( *b )[6] = factor->blocks[n + j];
			float w[6][6];
			memcpy( w, b, sizeof( w ) );
			float* g = factor->rhs[factor->rows[j]];
			for ( int r = 0; r < 6; ++r )
			{
				b3SolveFactored( d, w[r], 6 );
				float s = 0.0f;
				for ( int c = 0; c < 6; ++c )
				{
					s += w[r][c] * factor->rhs[i][c];
				}
				g[r] -= s;
			}
			for ( int k = first; k <= j; ++k )
			{
				const float( *other )[6] = (const float( * )[6])factor->blocks[n + k];
				float( *out )[6] = factor->blocks[*target++];
				for ( int r = 0; r < 6; ++r )
				{
					int columns = k == j ? r + 1 : 6;
					for ( int c = 0; c < columns; ++c )
					{
						out[r][c] -= w[r][0] * other[c][0] + w[r][1] * other[c][1] + w[r][2] * other[c][2] +
									 w[r][3] * other[c][3] + w[r][4] * other[c][4] + w[r][5] * other[c][5];
					}
				}
			}
		}
	}

	for ( int i = n - 1; i >= 0; --i )
	{
		float* x = factor->rhs[i];
		for ( int j = factor->columnStart[i]; j < factor->columnStart[i + 1]; ++j )
		{
			const float( *b )[6] = (const float( * )[6])factor->blocks[n + j];
			const float* y = factor->rhs[factor->rows[j]];
			for ( int r = 0; r < 6; ++r )
			{
				for ( int c = 0; c < 6; ++c )
				{
					x[c] -= b[r][c] * y[r];
				}
			}
		}
		b3SolveFactored( factor->blocks[i], x, 6 );

		b3BodyState* state = states + factor->bodies[i];
		state->linearVelocity = b3Add( state->linearVelocity, (b3Vec3){ x[0], x[1], x[2] } );
		if ( solver->bodies[factor->bodies[i]].rotates )
		{
			state->angularVelocity = b3Add( state->angularVelocity, (b3Vec3){ x[3], x[4], x[5] } );
		}
	}
}

static void b3SolveGroupFactor( b3AvbdSolver* solver, b3BodyState* states, b3GroupFactor* factor )
{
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
			return;
		}
	}
}

static void b3UpdateMultipliers( b3AvbdSolver* solver, b3BodyState* states )
{
	b3BodyState dummyState = b3_identityBodyState;
	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;

		float impulses[B3_AVBD_MAX_JOINT_ROWS];
		float stiffness[B3_AVBD_MAX_JOINT_ROWS];
		b3EvaluateRows( constraint, rows, stateA, stateB, false, impulses, stiffness );
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			rows[j].impulse = impulses[j];
			if ( rows[j].soft )
			{
				continue;
			}

			// A contact's multiplier holds what keeps it from going further in, and at most one push out of the
			// overlap on top. Without the cap, a body wedged between contacts that can not all push out at once (a
			// player inside a hull) winds the multiplier up step after step, and the machine is flung when it lets go.
			float target = impulses[j];
			if ( rows[j].type == b3_avbdNormal && rows[j].bias < 0.0f )
			{
				float hold = b3MaxFloat( target + rows[j].penalty * rows[j].bias, 0.0f );
				target = b3MinFloat( target, hold - rows[j].mass * rows[j].bias );
			}
			rows[j].lambda += rows[j].step * ( target - rows[j].lambda );
		}
	}
}

// Guest joints act on the velocity directly. What they add is an external impulse to the block solve.
static void b3RunGuestJoints( b3AvbdSolver* solver, b3StepContext* context, bool warmStart, bool useBias )
{
	for ( int i = 0; i < solver->guestCount; ++i )
	{
		b3JointSim* joint = solver->guestJoints[i];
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
static void b3GuessVelocities( b3AvbdSolver* solver, b3StepContext* context )
{
	b3BodyState* states = context->states;
	for ( int i = 0; i < solver->bodyCount; ++i )
	{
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
			const b3AvbdRow* rows = solver->rows + constraint->rowStart;
			for ( int k = 0; k < constraint->rowCount; ++k )
			{
				float rate = b3Dot( rows[k].axis, dv ) + b3Dot( side == 0 ? rows[k].angularA : rows[k].angularB, dw );
				work += side == 0 ? rows[k].impulse * rate : -rows[k].impulse * rate;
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

static void b3AvbdIterate( b3AvbdSolver* solver, b3StepContext* context, int iterations, b3AvbdPass pass )
{
	bool useBias = pass == b3_avbdSolvePass;
	for ( int iteration = 0; iteration < iterations; ++iteration )
	{
		if ( pass != b3_avbdRestitutionPass )
		{
			b3RunGuestJoints( solver, context, false, useBias );
		}

		// Alternate direction so error travels both ways along a chain and no side of a machine is favored
		bool reverse = ( iteration & 1 ) != ( useBias ? 0 : 1 );
		for ( int i = 0; i < solver->bodyCount; ++i )
		{
			int index = reverse ? solver->bodyCount - 1 - i : i;
			int groupIndex = solver->bodies[index].group;
			if ( groupIndex == B3_NULL_INDEX || solver->groups[groupIndex].factor == NULL )
			{
				b3SolveBody( solver, context->states, index );
			}
			else if ( solver->groupBodies[solver->groups[groupIndex].bodyStart] == index )
			{
				b3SolveGroupFactor( solver, context->states, solver->groups[groupIndex].factor );
			}
		}
		for ( int i = 0; i < solver->groupCount; ++i )
		{
			if ( solver->groups[i].factor == NULL )
			{
				b3SolveGroup( solver, context->states, solver->groups + i );
			}
		}
		b3UpdateMultipliers( solver, context->states );
	}
}

static void b3CheckJointThresholds( b3AvbdSolver* solver, b3StepContext* context )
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

static void b3StoreRowImpulses( b3AvbdSolver* solver )
{
	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
		const b3AvbdRow* rows = solver->rows + constraint->rowStart;
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			*rows[j].store = rows[j].impulse;
		}
	}
}

void b3AvbdBeginSubstep( b3AvbdSolver* solver, b3StepContext* context )
{
	for ( int i = 0; i < solver->bodyCount; ++i )
	{
		solver->bodies[i].linearStart = context->states[i].linearVelocity;
		solver->bodies[i].angularStart = context->states[i].angularVelocity;
	}
}

void b3AvbdSolve( b3AvbdSolver* solver, b3StepContext* context )
{
	b3BodyState* states = context->states;
	b3BodyState dummyState = b3_identityBodyState;

	for ( int i = 0; i < solver->bodyCount; ++i )
	{
		solver->bodies[i].linearTarget = states[i].linearVelocity;
		solver->bodies[i].angularTarget = states[i].angularVelocity;
	}

	float contactSpeed = context->world->contactSpeed;
	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		b3AvbdConstraint* constraint = solver->constraints + i;
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		if ( constraint->joint != NULL )
		{
			constraint->rowCount = b3BuildJointRows( context, constraint->joint, stateA, stateB, rows );
		}
		else
		{
			b3UpdateContactBias( constraint, rows, stateA, stateB, context->inv_h, contactSpeed, true );
			for ( int j = 0; j < constraint->rowCount; ++j )
			{
				rows[j].lambda *= 1.0f - B3_AVBD_CONTACT_FADE;
			}
		}
	}

	b3UpdateGroupArms( solver, context );
	b3RunGuestJoints( solver, context, true, true );

	// Start from the velocity the previous impulses would give
	if ( context->enableWarmStarting )
	{
		b3GuessVelocities( solver, context );
	}

	b3AvbdIterate( solver, context, B3_AVBD_ITERATIONS, b3_avbdSolvePass );
	b3StoreRowImpulses( solver );
	b3CheckJointThresholds( solver, context );
}

void b3AvbdRelax( b3AvbdSolver* solver, b3StepContext* context )
{
	b3BodyState* states = context->states;
	b3BodyState dummyState = b3_identityBodyState;

	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		b3AvbdConstraint* constraint = solver->constraints + i;
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		if ( constraint->joint == NULL )
		{
			b3UpdateContactBias( constraint, rows, stateA, stateB, context->inv_h, 0.0f, false );
			continue;
		}
		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			rows[j].bias = rows[j].relaxBias;
		}
	}

	b3AvbdIterate( solver, context, B3_AVBD_RELAX_ITERATIONS, b3_avbdRelaxPass );

	b3StoreRowImpulses( solver );

	// Totals over the step, for events and force queries
	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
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

// Bounces are one more solve, for the change in velocity they cause. Joints and resting contacts take part, so an impact
// travels through a machine or a stack within the step.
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
		const b3AvbdConstraint* constraint = solver->constraints + i;
		b3AvbdRow* rows = solver->rows + constraint->rowStart;
		const b3BodyState* stateA = constraint->indexA == B3_NULL_INDEX ? &dummyState : states + constraint->indexA;
		const b3BodyState* stateB = constraint->indexB == B3_NULL_INDEX ? &dummyState : states + constraint->indexB;
		b3Vec3 v = b3Sub( stateB->linearVelocity, stateA->linearVelocity );
		if ( constraint->manifold != NULL )
		{
			b3UpdateContactBias( constraint, rows, stateA, stateB, context->inv_h, 0.0f, false );
		}

		for ( int j = 0; j < constraint->rowCount; ++j )
		{
			b3AvbdRow* row = rows + j;
			row->lambda = 0.0f;
			row->impulse = 0.0f;
			row->step = 1.0f;

			float speed = b3Dot( row->axis, v ) + b3Dot( row->angularB, stateB->angularVelocity ) -
						  b3Dot( row->angularA, stateA->angularVelocity );
			if ( row->type == b3_avbdNormal )
			{
				b3ManifoldConstraintPoint* cp = constraint->manifold->points + j;
				float restitution = constraint->contact->restitution;

				// The total is zero for speculative points
				float compression = cp->totalNormalImpulse;
				row->penalty = B3_AVBD_RESTITUTION_PENALTY * row->mass;
				if ( restitution > 0.0f && cp->relativeVelocity < -threshold && compression > 0.0f )
				{
					// Poisson restitution. Never give back more than the share that was taken, so energy can not grow.
					float approach = b3MaxFloat( -row->mass * speed, 0.0f );
					row->type = b3_avbdBox;
					row->bias = restitution * cp->relativeVelocity;
					row->lower = 0.0f;
					row->upper = FLT_MAX;
					row->cap = restitution * ( compression + approach ) + approach;
					armed = true;
				}
			}
			else if ( row->soft || row->type != b3_avbdBox || row->lower != -FLT_MAX || row->upper != FLT_MAX )
			{
				// Friction, springs, motors and limits sit this out
				row->penalty = 0.0f;
			}
			else
			{
				row->bias = -speed;
			}
		}
	}

	if ( armed == false )
	{
		return;
	}

	// Solve without the caps, then pin whatever went over its cap and let the rest adjust. Clamping inside the solve would
	// flip between bouncing fully and not at all.
	for ( int pass = 0; pass <= context->world->restitutionIterations; ++pass )
	{
		b3AvbdIterate( solver, context, 1, b3_avbdRestitutionPass );
		for ( int i = 0; i < solver->constraintCount; ++i )
		{
			const b3AvbdConstraint* constraint = solver->constraints + i;
			b3AvbdRow* rows = solver->rows + constraint->rowStart;
			for ( int j = 0; j < constraint->rowCount; ++j )
			{
				if ( rows[j].cap > 0.0f && rows[j].impulse > rows[j].cap )
				{
					rows[j].lower = rows[j].upper = rows[j].lambda = rows[j].cap;
					rows[j].penalty = 0.0f;
				}
			}
		}
	}
	b3AvbdIterate( solver, context, 1, b3_avbdRestitutionPass );

	for ( int i = 0; i < solver->constraintCount; ++i )
	{
		const b3AvbdConstraint* constraint = solver->constraints + i;
		const b3AvbdRow* rows = solver->rows + constraint->rowStart;
		b3ManifoldConstraint* m = constraint->manifold;
		for ( int j = 0; m != NULL && j < m->pointCount; ++j )
		{
			float impulse = rows[j].impulse;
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
}
