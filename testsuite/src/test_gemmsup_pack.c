/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2014, The University of Texas at Austin

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are
   met:
    - Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    - Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    - Neither the name(s) of the copyright holder(s) nor the names of its
      contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
   HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
   LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
   DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/

#include "blis.h"
#include "test_libblis.h"

//
// Test gemm on the small/unpacked (sup) code path with packing of A and/or B
// requested via the rntm_t, as BLIS_PACK_A and BLIS_PACK_B do globally.
//
// Whether A and B are packed to micropanels or to plain row storage depends on
// the storage of all three operands, so every combination of the requested
// storage schemes is tested.
//
// NOTE: Datatypes for which the sub-configuration does not enable sup handling
// are computed by the conventional gemm implementation instead.
//

// Static variables.
static char*     o_types                   = "mmm"; // c a b
static char*     p_types                   = "";
static thresh_t  thresh[BLIS_NUM_FP_TYPES] = { { 1e-04, 1e-05 },   // warn, pass for s
                                               { 1e-04, 1e-05 },   // warn, pass for c
                                               { 1e-13, 1e-14 },   // warn, pass for d
                                               { 1e-13, 1e-14 } }; // warn, pass for z

// Local prototypes.
void libblis_test_gemmsup_pack_check
     (
       test_params_t* params,
       obj_t*         alpha,
       obj_t*         a,
       obj_t*         b,
       obj_t*         beta,
       obj_t*         c,
       obj_t*         c_orig,
       double*        resid
     );



static void libblis_test_gemmsup_pack_deps
     (
       thread_data_t* tdata,
       test_params_t* params,
       test_op_t*     op
     )
{
	libblis_test_randv( tdata, params, &(op->ops->randv) );
	libblis_test_randm( tdata, params, &(op->ops->randm) );
	libblis_test_normfv( tdata, params, &(op->ops->normfv) );
	libblis_test_subv( tdata, params, &(op->ops->subv) );
	libblis_test_copym( tdata, params, &(op->ops->copym) );
	libblis_test_gemv( tdata, params, &(op->ops->gemv) );
}



static bool libblis_test_gemmsup_pack_experiment
     (
       bool           pack_a,
       bool           pack_b,
       test_params_t* params,
       test_op_t*     op,
       char*          sc_str,
       char*          dc_str,
       unsigned int   p_cur,
       double*        perf,
       double*        resid
     )
{
	double       time_min  = DBL_MAX;
	double       time;

	num_t        datatype;

	dim_t        m, n, k;

	obj_t        alpha, a, b, beta, c;
	obj_t        c_save;

	rntm_t       rntm;

	const cntx_t* cntx = bli_gks_query_cntx();

	// Use the datatype of the first char in the datatype combination string.
	bli_param_map_char_to_blis_dt( dc_str[0], &datatype );

	// Map the dimension specifier to actual dimensions.
	m = libblis_test_get_dim_from_prob_size( op->dim_spec[0], p_cur );
	n = libblis_test_get_dim_from_prob_size( op->dim_spec[1], p_cur );
	k = libblis_test_get_dim_from_prob_size( op->dim_spec[2], p_cur );

	// The sup code path is taken if at least one dimension is below its
	// threshold. Limit k accordingly, unless sup is disabled (zero threshold).
	const dim_t kt = bli_cntx_get_blksz_def_dt( datatype, BLIS_KT, cntx );
	if ( 1 < kt ) k = bli_min( k, kt - 1 );

	// Each problem size is run twice, the second time with m and n swapped, so
	// that both the block-panel (var2m) and panel-block (var1n) algorithms are
	// reached. dim_aux[0] tells the two runs apart.
	const bool is_swapped = ( op->dim_aux[0] == 1 );
	if ( is_swapped ) { dim_t tmp = m; m = n; n = tmp; }

	// Store the actual dimensions so that the driver prints them.
	op->dim_spec[0] = m;
	op->dim_spec[1] = n;
	op->dim_spec[2] = k;
	op->dim_aux[0]  = 1;

	// Create test scalars.
	bli_obj_scalar_init_detached( datatype, &alpha );
	bli_obj_scalar_init_detached( datatype, &beta );

	// Create test operands. The storage string is ordered c, a, b.
	libblis_test_mobj_create( params, datatype, BLIS_NO_TRANSPOSE,
	                          sc_str[1], m, k, &a );
	libblis_test_mobj_create( params, datatype, BLIS_NO_TRANSPOSE,
	                          sc_str[2], k, n, &b );
	libblis_test_mobj_create( params, datatype, BLIS_NO_TRANSPOSE,
	                          sc_str[0], m, n, &c );
	libblis_test_mobj_create( params, datatype, BLIS_NO_TRANSPOSE,
	                          sc_str[0], m, n, &c_save );

	// Set alpha and beta. (The imaginary parts are ignored in the real domain.)
	bli_setsc(  2.0,  0.2, &alpha );
	bli_setsc(  1.2,  0.5, &beta );

	// Randomize A, B, and C, and save C.
	libblis_test_mobj_randomize( params, TRUE, &a );
	libblis_test_mobj_randomize( params, TRUE, &b );
	libblis_test_mobj_randomize( params, TRUE, &c );
	bli_copym( &c, &c_save );

	// Request packing, keeping all other global runtime settings.
	bli_rntm_init_from_global( &rntm );
	bli_rntm_set_pack_a( pack_a, &rntm );
	bli_rntm_set_pack_b( pack_b, &rntm );

	// Repeat the experiment n_repeats times and record results.
	for ( unsigned int i = 0; i < params->n_repeats; ++i )
	{
		bli_copym( &c_save, &c );

		time = bli_clock();

		bli_gemm_ex( &alpha, &a, &b, &beta, &c, NULL, &rntm );

		time_min = bli_clock_min_diff( time_min, time );
	}

	// Estimate the performance of the best experiment repeat.
	*perf = libblis_test_l3_flops( BLIS_GEMM, &a, &b, &c ) / time_min / FLOPS_PER_UNIT_PERF;

	// Perform checks.
	libblis_test_gemmsup_pack_check( params, &alpha, &a, &b, &beta, &c, &c_save, resid );

	// Zero out performance and residual if output matrix is empty.
	libblis_test_check_empty_problem( &c, perf, resid );

	// Free the test objects.
	bli_obj_free( &a );
	bli_obj_free( &b );
	bli_obj_free( &c );
	bli_obj_free( &c_save );

	return is_swapped;
}



static bool libblis_test_gemmsup_packa_experiment
     (
       test_params_t* params,
       test_op_t*     op,
       iface_t        iface,
       char*          dc_str,
       char*          pc_str,
       char*          sc_str,
       unsigned int   p_cur,
       double*        perf,
       double*        resid
     )
{
	return libblis_test_gemmsup_pack_experiment( TRUE, FALSE, params, op, sc_str,
	                                             dc_str, p_cur, perf, resid );
}

static bool libblis_test_gemmsup_packb_experiment
     (
       test_params_t* params,
       test_op_t*     op,
       iface_t        iface,
       char*          dc_str,
       char*          pc_str,
       char*          sc_str,
       unsigned int   p_cur,
       double*        perf,
       double*        resid
     )
{
	return libblis_test_gemmsup_pack_experiment( FALSE, TRUE, params, op, sc_str,
	                                             dc_str, p_cur, perf, resid );
}

static bool libblis_test_gemmsup_packab_experiment
     (
       test_params_t* params,
       test_op_t*     op,
       iface_t        iface,
       char*          dc_str,
       char*          pc_str,
       char*          sc_str,
       unsigned int   p_cur,
       double*        perf,
       double*        resid
     )
{
	return libblis_test_gemmsup_pack_experiment( TRUE, TRUE, params, op, sc_str,
	                                             dc_str, p_cur, perf, resid );
}



void libblis_test_gemmsup_pack
     (
       thread_data_t* tdata,
       test_params_t* params,
       test_op_t*     op
     )
{

	// Return early if this test has already been done.
	if ( libblis_test_op_is_done( op ) ) return;

	// Return early if operation is disabled.
	if ( libblis_test_op_is_disabled( op ) ||
	     libblis_test_l3_is_disabled( op ) ) return;

	// Call dependencies first.
	if ( TRUE ) libblis_test_gemmsup_pack_deps( tdata, params, op );

	op->dim_aux[0] = 0; // Start with m and n not swapped.

	// Execute the test driver for each combination of packed operands. The sup
	// interface type makes the driver test all storage combinations.
	libblis_test_op_driver( tdata, params, op, BLIS_TEST_SEQ_SUP_UKERNEL,
	                        "gemmsup_packa", p_types, o_types, thresh,
	                        libblis_test_gemmsup_packa_experiment );
	libblis_test_op_driver( tdata, params, op, BLIS_TEST_SEQ_SUP_UKERNEL,
	                        "gemmsup_packb", p_types, o_types, thresh,
	                        libblis_test_gemmsup_packb_experiment );
	libblis_test_op_driver( tdata, params, op, BLIS_TEST_SEQ_SUP_UKERNEL,
	                        "gemmsup_packab", p_types, o_types, thresh,
	                        libblis_test_gemmsup_packab_experiment );
}



void libblis_test_gemmsup_pack_check
     (
       test_params_t* params,
       obj_t*         alpha,
       obj_t*         a,
       obj_t*         b,
       obj_t*         beta,
       obj_t*         c,
       obj_t*         c_orig,
       double*        resid
     )
{
	num_t  dt      = bli_obj_dt( c );
	num_t  dt_real = bli_obj_dt_proj_to_real( c );

	dim_t  m       = bli_obj_length( c );
	dim_t  n       = bli_obj_width( c );
	dim_t  k       = bli_obj_width( a );

	obj_t  norm;
	obj_t  t, v, w, z;

	double junk;

	//
	// Pre-conditions:
	// - a is randomized.
	// - b is randomized.
	// - c_orig is randomized.
	//
	// Under these conditions, we assume that the implementation for
	//
	//   C := beta * C_orig + alpha * A * B
	//
	// is functioning correctly if
	//
	//   normfv( v - z )
	//
	// is negligible, where
	//
	//   v = C * t
	//   z = ( beta * C_orig + alpha * A * B ) * t
	//     = beta * C_orig * t + alpha * A * w,  w = B * t
	//

	bli_obj_scalar_init_detached( dt_real, &norm );

	bli_obj_create( dt, n, 1, 0, 0, &t );
	bli_obj_create( dt, m, 1, 0, 0, &v );
	bli_obj_create( dt, k, 1, 0, 0, &w );
	bli_obj_create( dt, m, 1, 0, 0, &z );

	libblis_test_vobj_randomize( params, TRUE, &t );

	bli_gemv( &BLIS_ONE, c, &t, &BLIS_ZERO, &v );

	bli_gemv( &BLIS_ONE, b, &t, &BLIS_ZERO, &w );
	bli_gemv( alpha, a, &w, &BLIS_ZERO, &z );
	bli_gemv( beta, c_orig, &t, &BLIS_ONE, &z );

	bli_subv( &z, &v );
	bli_normfv( &v, &norm );
	bli_getsc( &norm, resid, &junk );

	bli_obj_free( &t );
	bli_obj_free( &v );
	bli_obj_free( &w );
	bli_obj_free( &z );
}

