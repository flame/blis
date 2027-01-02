/*
   Concurrent first-use regression test for machval, lsame, and clock.
   Link against the static BLIS library with pthreads and libm.
*/

#define _XOPEN_SOURCE 700
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include "blis.h"

#define NTHREADS 16
#define NPARAMS BLIS_NUM_MACH_PARAMS
#define REPEATS 1000

typedef struct
{
	float s[NPARAMS];
	double d[NPARAMS];
	scomplex c[NPARAMS];
	dcomplex z[NPARAMS];
	double first_clock;
	double last_clock;
	int failed;
} result_t;

static pthread_barrier_t barrier;
static result_t results[NTHREADS];

static void *worker( void *arg )
{
	result_t *result = arg;
	pthread_barrier_wait( &barrier );
	result->first_clock = bli_clock();

	for ( int i = 0; i < NPARAMS; ++i )
	{
		machval_t p = BLIS_MACH_PARAM_FIRST + i;
		if ( ( result - results ) % 2 == 0 )
		{
			bli_smachval( p, &result->s[i] );
			bli_dmachval( p, &result->d[i] );
			bli_cmachval( p, &result->c[i] );
			bli_zmachval( p, &result->z[i] );
		}
		else
		{
			bli_cmachval( p, &result->c[i] );
			bli_zmachval( p, &result->z[i] );
			bli_smachval( p, &result->s[i] );
			bli_dmachval( p, &result->d[i] );
		}
	}

	for ( int i = 0; i < REPEATS; ++i )
	{
		char a = 'a' + i % 26;
		char b = 'A' + i % 26;
		char c = 'A' + ( i + 1 ) % 26;
		if ( !bli_lsame( &a, &b, 1, 1 ) || bli_lsame( &a, &c, 1, 1 ) )
			result->failed = 1;
		double now = bli_clock();
		if ( !isfinite( now ) || now < result->first_clock )
			result->failed = 1;
		result->last_clock = now;
	}
	return NULL;
}

int main( void )
{
	pthread_t threads[NTHREADS];
	if ( pthread_barrier_init( &barrier, NULL, NTHREADS ) != 0 )
		return 1;
	for ( int t = 0; t < NTHREADS; ++t )
		if ( pthread_create( &threads[t], NULL, worker, &results[t] ) != 0 )
			exit( 1 );
	for ( int t = 0; t < NTHREADS; ++t )
		if ( pthread_join( threads[t], NULL ) != 0 )
			return 1;
	pthread_barrier_destroy( &barrier );

	for ( int t = 0; t < NTHREADS; ++t )
	{
		result_t *r = &results[t];
		if ( r->failed || r->last_clock < r->first_clock )
			return 1;
		for ( int i = 0; i < NPARAMS; ++i )
		{
			if ( r->s[i] != results[0].s[i] || r->d[i] != results[0].d[i] ||
				 bli_creal( r->c[i] ) != r->s[i] || bli_cimag( r->c[i] ) != 0 ||
				 bli_zreal( r->z[i] ) != r->d[i] || bli_zimag( r->z[i] ) != 0 )
				return 1;
		}
	}
	if ( results[0].s[0] <= 0 || results[0].d[0] <= 0 )
		return 1;
	for ( int i = 0; i < NPARAMS - 1; ++i )
	{
		char param;
		bli_param_map_blis_to_netlib_machval( BLIS_MACH_PARAM_FIRST + i, &param );
		if ( results[0].s[i] != bli_slamch( &param, 1 ) ||
			 results[0].d[i] != bli_dlamch( &param, 1 ) )
			return 1;
	}
	if ( results[0].s[NPARAMS - 1] != results[0].s[0] * results[0].s[0] ||
		 results[0].d[NPARAMS - 1] != results[0].d[0] * results[0].d[0] )
		return 1;
	puts( "concurrent base initialization passed" );
	return 0;
}
