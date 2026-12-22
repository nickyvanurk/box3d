// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "platform.h"
#include "core.h"
#include "scheduler.h"

#include "box3d/base.h"
#include "box3d/constants.h"
#include "box3d/types.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

enum b3SchedulerTaskStatus
{
	b3_schedulerFree = 0,
	b3_schedulerPending = 1,
	b3_schedulerClaimed = 2,
	b3_schedulerComplete = 3,
};

typedef struct b3SchedulerTask
{
	b3TaskCallback* callback;
	void* taskContext;
	b3AtomicInt status;
} b3SchedulerTask;

typedef struct b3SchedulerWorkerContext
{
	struct b3Scheduler* scheduler;
	int threadIndex;
} b3SchedulerWorkerContext;

typedef struct b3Scheduler
{
	b3Thread* threads[B3_MAX_WORKERS];
	b3SchedulerWorkerContext workerContexts[B3_MAX_WORKERS];

	// total workers including main thread
	int workerCount;

	// threads created = workerCount - 1
	int threadCount;

	b3SchedulerTask tasks[B3_MAX_TASKS];
	b3AtomicInt nextSlot;

	b3Semaphore* taskSemaphore;
	b3AtomicInt shutdown;

	// Workers asleep on the semaphore, or about to be. An enqueue wakes one only
	// when there is one: a worker that is spinning finds the task by itself.
	b3AtomicInt sleepers;
} b3Scheduler;

// How long a worker that ran out of tasks keeps looking before it sleeps.
//
// A step is many short phases (the solver's stages, collide, finalize) with
// serial work between them, and a sleeping worker costs a wake per task: on a
// pthreads build in a browser or Node, a futex wake of a Web Worker is tens of
// microseconds, longer than a whole phase of a small world. Spinning through
// the gaps of one step and sleeping between steps is what mechacraft's job
// system does (`kSpinsBeforeSleep`, core/jobs/job_system.cpp).
#define B3_SCHEDULER_SPINS 4096

// Try to claim and execute one pending task.
// Returns true if work was performed, false otherwise.
static bool b3SchedulerExecuteOne( b3Scheduler* scheduler )
{
	int taskCount = b3AtomicLoadInt( &scheduler->nextSlot );
	for ( int t = 0; t < taskCount; ++t )
	{
		b3SchedulerTask* task = scheduler->tasks + t;
		if ( b3AtomicLoadInt( &task->status ) != b3_schedulerPending )
		{
			continue;
		}

		if ( b3AtomicCompareExchangeInt( &task->status, b3_schedulerPending, b3_schedulerClaimed ) == false )
		{
			continue;
		}

		task->callback( task->taskContext );

		b3AtomicStoreInt( &task->status, b3_schedulerComplete );
		return true;
	}

	return false;
}

// Background worker thread entry point.
static void b3SchedulerWorkerMain( void* context )
{
	b3SchedulerWorkerContext* workerContext = context;
	b3Scheduler* scheduler = workerContext->scheduler;

	while ( b3AtomicLoadInt( &scheduler->shutdown ) == 0 )
	{
		// Claim and execute all available work, then keep looking for a while.
		bool found = false;
		for ( int spin = 0; spin < B3_SCHEDULER_SPINS; ++spin )
		{
			if ( b3SchedulerExecuteOne( scheduler ) )
			{
				found = true;
				spin = -1;
				continue;
			}
		}

		if ( found )
		{
			continue;
		}

		// Counted as asleep before the last look, so an enqueue that lands
		// between the look and the wait still signals. A signal that finds this
		// worker awake leaves one spurious wake, which only spins and sleeps again.
		b3AtomicFetchAddInt( &scheduler->sleepers, 1 );
		if ( b3SchedulerExecuteOne( scheduler ) == false && b3AtomicLoadInt( &scheduler->shutdown ) == 0 )
		{
			b3WaitSemaphore( scheduler->taskSemaphore );
		}

		b3AtomicFetchAddInt( &scheduler->sleepers, -1 );
	}
}

b3Scheduler* b3CreateScheduler( int workerCount )
{
	B3_ASSERT( 0 < workerCount && workerCount <= B3_MAX_WORKERS );

	b3Scheduler* scheduler = b3Alloc( sizeof( b3Scheduler ) );
	memset( scheduler, 0, sizeof( b3Scheduler ) );

	scheduler->workerCount = workerCount;
	int threadCount = workerCount - 1;
	scheduler->threadCount = threadCount;
	scheduler->taskSemaphore = b3CreateSemaphore( 0 );
	b3AtomicStoreInt( &scheduler->shutdown, 0 );
	b3AtomicStoreInt( &scheduler->nextSlot, 0 );
	b3AtomicStoreInt( &scheduler->sleepers, 0 );

	// Background threads use indices 1..workerCount-1.
	// Main thread uses index 0.
	for ( int i = 0; i < threadCount; ++i )
	{
		scheduler->workerContexts[i].scheduler = scheduler;
		scheduler->workerContexts[i].threadIndex = i + 1;

		char name[32];
		snprintf( name, sizeof( name ), "box3d_worker_%02d", i + 1 );
		scheduler->threads[i] = b3CreateThread( b3SchedulerWorkerMain, scheduler->workerContexts + i, name );
	}

	return scheduler;
}

void b3DestroyScheduler( b3Scheduler* scheduler )
{
	b3AtomicStoreInt( &scheduler->shutdown, 1 );

	// Wake all background threads so they see the shutdown flag
	for ( int i = 0; i < scheduler->threadCount; ++i )
	{
		b3SignalSemaphore( scheduler->taskSemaphore );
	}

	for ( int i = 0; i < scheduler->threadCount; ++i )
	{
		b3JoinThread( scheduler->threads[i] );
		scheduler->threads[i] = NULL;
	}

	b3DestroySemaphore( scheduler->taskSemaphore );
	b3Free( scheduler, sizeof( b3Scheduler ) );
}

void b3ResetScheduler( b3Scheduler* scheduler )
{
	b3AtomicStoreInt( &scheduler->nextSlot, 0 );
}

void* b3SchedulerEnqueueTask( b3TaskCallback* task, void* taskContext, void* userContext, b3TaskType taskType )
{
	B3_UNUSED( taskType );
	b3Scheduler* scheduler = userContext;

	int slot = b3AtomicFetchAddInt( &scheduler->nextSlot, 1 );
	B3_ASSERT( slot < B3_MAX_TASKS );

	b3SchedulerTask* schedulerTask = scheduler->tasks + slot;
	schedulerTask->callback = task;
	schedulerTask->taskContext = taskContext;

	// Memory fence: status must be published after callback and context are written
	b3AtomicStoreInt( &schedulerTask->status, b3_schedulerPending );

	// One wake per enqueue is enough, and none while every worker is awake:
	// at most one worker picks up each task, and a spinning one finds it.
	if ( b3AtomicLoadInt( &scheduler->sleepers ) > 0 )
	{
		b3SignalSemaphore( scheduler->taskSemaphore );
	}

	return schedulerTask;
}

void b3SchedulerFinishTask( void* userTask, void* userContext )
{
	if ( userTask == NULL )
	{
		return;
	}

	b3Scheduler* scheduler = userContext;
	b3SchedulerTask* waitTask = userTask;

	// Main thread helps execute any available work while waiting for the
	// target task to complete. This keeps the main thread from idling when
	// background threads are busy on other tasks from the same phase.
	while ( b3AtomicLoadInt( &waitTask->status ) != b3_schedulerComplete )
	{
		if ( b3SchedulerExecuteOne( scheduler ) == false )
		{
			b3Yield();
		}
	}
}
