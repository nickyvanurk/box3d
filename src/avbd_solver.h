// SPDX-FileCopyrightText: 2026 Nick van Urk
// SPDX-License-Identifier: MIT

#pragma once

#include "solver.h"

typedef struct b3AvbdSolver b3AvbdSolver;

// Allocates from the world stack, so this must run before the solver task is launched.
b3AvbdSolver* b3CreateAvbdSolver( b3World* world, b3StepContext* context );
void b3DestroyAvbdSolver( b3World* world, b3AvbdSolver* solver );

// Once per step. Splits the bodies into parts that share nothing, one per worker block.
void b3AvbdPrepare( b3AvbdSolver* solver, b3StepContext* context );
void b3AvbdFinish( b3AvbdSolver* solver, b3StepContext* context );
int b3AvbdGetPartCount( const b3AvbdSolver* solver );

// Once per substep for every body, before velocities are integrated. Bodies in [startIndex, endIndex).
void b3AvbdBeginSubstep( b3AvbdSolver* solver, b3StepContext* context, int startIndex, int endIndex );

// Once per substep for every part, after velocities are integrated and external force models have run. Parts may run
// at once on different threads.
void b3AvbdSolvePart( b3AvbdSolver* solver, b3StepContext* context, int partIndex );

// Once per substep, after every part is solved
void b3AvbdCheckJointThresholds( b3AvbdSolver* solver, b3StepContext* context );

// Once per substep for every part, after positions are integrated. Removes the velocity added by error correction.
void b3AvbdRelaxPart( b3AvbdSolver* solver, b3StepContext* context, int partIndex );
