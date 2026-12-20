// SPDX-FileCopyrightText: 2026 Nick van Urk
// SPDX-License-Identifier: MIT

#pragma once

#include "solver.h"

typedef struct b3AvbdSolver b3AvbdSolver;

// Allocates from the world stack, so this must run before the solver task is launched.
b3AvbdSolver* b3CreateAvbdSolver( b3World* world, b3StepContext* context );
void b3DestroyAvbdSolver( b3World* world, b3AvbdSolver* solver );

// Once per step
void b3AvbdPrepare( b3AvbdSolver* solver, b3StepContext* context );
void b3AvbdFinish( b3AvbdSolver* solver, b3StepContext* context );

// Once per substep, before velocities are integrated
void b3AvbdBeginSubstep( b3AvbdSolver* solver, b3StepContext* context );

// Once per substep, after velocities are integrated and external force models have run
void b3AvbdSolve( b3AvbdSolver* solver, b3StepContext* context );

// Once per substep, after positions are integrated. Removes the velocity added by error correction.
void b3AvbdRelax( b3AvbdSolver* solver, b3StepContext* context );
