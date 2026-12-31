#include "blis.h"
#include <stdio.h>
#include <stdlib.h>

// Test every real/complex and single/double precision combination through
// both the typed API and the object API. Assignment to a typed function
// pointer additionally checks the public signature.
#undef  GENTFUNC2
#define GENTFUNC2( ctype_x, ctype_y, chx, chy, opname ) \
\
static bool PASTECH(chx,chy,opname)( void ) \
{ \
	void (*castv)( conj_t, dim_t, const ctype_x*, inc_t, ctype_y*, inc_t ) = \
			PASTEMAC(chx,chy,castv); \
	void (*castm)( trans_t, dim_t, dim_t, const ctype_x*, inc_t, inc_t, \
								 ctype_y*, inc_t, inc_t ) = PASTEMAC(chx,chy,castm); \
	void (*castnzm)( trans_t, dim_t, dim_t, const ctype_x*, inc_t, inc_t, \
									 ctype_y*, inc_t, inc_t ) = PASTEMAC(chx,chy,castnzm); \
	num_t dt_x, dt_y; \
	bli_param_map_char_to_blis_dt( #chx[0], &dt_x ); \
	bli_param_map_char_to_blis_dt( #chy[0], &dt_y ); \
	ctype_x x[8]; \
	ctype_y y[8]; \
	obj_t xo, yo; \
\
	for ( int i = 0; i < 8; ++i ) \
		bli_tsets( z,chx, (double)(i+1), (double)(2*i+1), x[i] ); \
\
	for ( int mode = 0; mode < 3; ++mode ) \
	{ \
		for ( int object = 0; object < 2; ++object ) \
		{ \
			for ( int i = 0; i < 8; ++i ) \
				bli_tsets( z,chy, -99.0, 77.0, y[i] ); \
\
			if ( mode == 0 ) \
			{ \
				if ( object ) \
				{ \
					bli_obj_create_with_attached_buffer( dt_x, 3, 1, x, 2, 6, &xo ); \
					bli_obj_create_with_attached_buffer( dt_y, 3, 1, y, 2, 6, &yo ); \
					bli_obj_set_conj( BLIS_CONJUGATE, &xo ); \
					bli_castv( &xo, &yo ); \
				} \
				else \
					castv( BLIS_CONJUGATE, 3, x, 2, y, 2 ); \
			} \
			else \
			{ \
				if ( object ) \
				{ \
					bli_obj_create_with_attached_buffer( dt_x, 2, 2, x, 4, 2, &xo ); \
					bli_obj_create_with_attached_buffer( dt_y, 2, 2, y, 4, 2, &yo ); \
					bli_obj_set_conjtrans( BLIS_CONJ_TRANSPOSE, &xo ); \
					if ( mode == 1 ) bli_castm( &xo, &yo ); \
					else             bli_castnzm( &xo, &yo ); \
				} \
				else \
				{ \
					if ( mode == 1 ) castm( BLIS_CONJ_TRANSPOSE, 2, 2, x, 4, 2, y, 4, 2 ); \
					else             castnzm( BLIS_CONJ_TRANSPOSE, 2, 2, x, 4, 2, y, 4, 2 ); \
				} \
			} \
\
			for ( int i = 0; i < 8; ++i ) \
			{ \
				double re, im; \
				double expected_re = -99.0, expected_im = 77.0; \
				bli_tgets( chy,z, y[i], re, im ); \
				if ( i % 2 == 0 && ( mode != 0 || i < 6 ) ) \
				{ \
					int src = mode == 0 ? i : ( i % 4 ) * 2 + i / 4 * 2; \
					expected_re = (double)(src+1); \
					if ( bli_is_complex( dt_x ) ) expected_im = -(double)(2*src+1); \
					else if ( mode != 2 )        expected_im = 0.0; \
				} \
				if ( bli_is_real( dt_y ) ) expected_im = 0.0; \
				if ( re != expected_re || im != expected_im ) \
				{ \
					fprintf( stderr, "%s: mode %d, object %d, element %d\n", \
									 __func__, mode, object, i ); \
					return FALSE; \
				} \
			} \
		} \
	} \
	return TRUE; \
}

INSERT_GENTFUNC2_BASIC( test_cast )
INSERT_GENTFUNC2_MIX_DP( test_cast )

int main( void )
{
	bli_init();

	bool pass = TRUE;

	#undef  GENTFUNC2
	#define GENTFUNC2( ctype_x, ctype_y, chx, chy, opname ) \
		if ( !PASTECH(chx,chy,opname)() ) pass = FALSE;

	INSERT_GENTFUNC2_BASIC( test_cast )
	INSERT_GENTFUNC2_MIX_DP( test_cast )

	bli_finalize();
	return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
