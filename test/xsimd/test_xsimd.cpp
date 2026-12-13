/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2026, Marco Barbone and the Flatiron Institute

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

// Checks and times the generic C++ kernels (ref_kernels/xsimd).
//
//   test_xsimd        correctness: gemm and gemmtrsm microkernels against
//                     scalar and reference ones, level-1v/1f kernels
//                     against the reference ones, gemm and trsm against the
//                     native context. Exit status 0 only if all pass.
//   test_xsimd bench  the xsimd kernels against the native ones of the
//                     configuration: gemm microkernel, gemm, trsm and
//                     level-1v/1f kernels. A report, no pass or fail.

#include "bli_l3_xsimd.hpp"
#include "bli_l1_xsimd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace
{

// Prints the arguments and a newline. A stream takes dim_t at any width.
template <typename... A>
void say( const A&... a )
{
	( std::cout << ... << a ) << '\n';
}

template <typename T>
num_t dt_of() { return std::is_same_v<T, float> ? BLIS_FLOAT : BLIS_DOUBLE; }

template <typename T>
const char* tname() { return std::is_same_v<T, float> ? "float" : "double"; }

template <typename T, int MR, int NV, int KU>
gemm_ukr_ft instance() { return &bli_xsimd::gemm<T, xsimd::default_arch, MR, NV, KU>; }

struct ukr
{
	const char* name;
	gemm_ukr_ft      f;
	dim_t       mr, nr;
};

// The library kernel of the active configuration, as the context gives it.
template <typename T>
ukr library_ukr( const cntx_t* cntx, const char* name )
{
	const num_t dt = dt_of<T>();
	return ukr{ name, reinterpret_cast<gemm_ukr_ft>( bli_cntx_get_ukr_dt( dt, BLIS_GEMM_UKR, cntx ) ),
	            bli_cntx_get_blksz_def_dt( dt, BLIS_MR, cntx ),
	            bli_cntx_get_blksz_def_dt( dt, BLIS_NR, cntx ) };
}

template <typename T>
std::vector<ukr> local_ukrs()
{
	constexpr dim_t L = bli_xsimd::lanes<T>;
	return {
		{ "xsimd 6x2v k4", instance<T, 6, 2, 4>(), 6, 2 * L },
		{ "xsimd 4x3v k4", instance<T, 4, 3, 4>(), 4, 3 * L },
		{ "xsimd 5x2v k4", instance<T, 5, 2, 4>(), 5, 2 * L },
		{ "xsimd 3x3v k4", instance<T, 3, 3, 4>(), 3, 3 * L },
		{ "xsimd 4x3v k2", instance<T, 4, 3, 2>(), 4, 3 * L },
		{ "xsimd 4x3v k8", instance<T, 4, 3, 8>(), 4, 3 * L },
		{ "xsimd 6x2v k8", instance<T, 6, 2, 8>(), 6, 2 * L },
	};
}

// Positive controls: each must make the check below fail.
gemm_ukr_ft control_base = nullptr;
dim_t  control_mr   = 0;

template <typename T>
void drops_last_k( dim_t m, dim_t n, dim_t k, const void* al, const void* a, const void* b,
                   const void* be, void* c, inc_t rs, inc_t cs, const auxinfo_t* d, const cntx_t* x )
{
	control_base( m, n, k > 0 ? k - 1 : 0, al, a, b, be, c, rs, cs, d, x );
}

template <typename T>
void writes_outside( dim_t m, dim_t n, dim_t k, const void* al, const void* a, const void* b,
                     const void* be, void* c, inc_t rs, inc_t cs, const auxinfo_t* d, const cntx_t* x )
{
	control_base( m, n, k, al, a, b, be, c, rs, cs, d, x );
	if ( m < control_mr ) static_cast<T*>( c )[ m * rs ] = T( 7 );
}

// Runs every m <= MR, n <= NR, k, alpha, beta and C storage. Elements
// outside the m x n tile hold a sentinel that must survive. beta == 0
// tiles start as NaN, which must not propagate.
template <typename T>
long check_ukr( const ukr& u, const cntx_t* cntx )
{
	std::mt19937 gen( 42 );
	std::uniform_real_distribution<T> dist( -1, 1 );
	const dim_t MR = u.mr, NR = u.nr;
	const dim_t ks[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9, 32, 33, 64, 257 };
	const T alphas[] = { T( 1 ), T( -0.7 ), T( 0 ) };
	const T betas[]  = { T( 0 ), T( 1 ), T( -0.5 ) };
	const T eps = std::numeric_limits<T>::epsilon();
	const T sentinel = T( 1234.5 );

	// row-stored, column-stored, general stride; leading dims padded
	struct layout { inc_t rs, cs; };
	const layout layouts[] = { { NR + 3, 1 }, { 1, MR + 2 }, { 2 * ( NR + 1 ) * 3, 3 } };

	std::vector<T> a( 257 * MR ), b( 257 * NR );
	for ( T& x : a ) x = dist( gen );
	for ( T& x : b ) x = dist( gen );

	long fails = 0;
	auxinfo_t data{};
	for ( const layout& ly : layouts )
	{
		const size_t len = size_t( ( MR - 1 ) * ly.rs + ( NR - 1 ) * ly.cs + 1 );
		std::vector<T> c( len ), c0( len );
		for ( dim_t k : ks )
		for ( T alpha : alphas )
		for ( T beta : betas )
		for ( dim_t m = 1; m <= MR; ++m )
		for ( dim_t n = 1; n <= NR; ++n )
		{
			std::fill( c.begin(), c.end(), sentinel );
			for ( dim_t i = 0; i < m; ++i )
				for ( dim_t j = 0; j < n; ++j )
					c[ i * ly.rs + j * ly.cs ] = beta == T( 0 ) ? std::numeric_limits<T>::quiet_NaN() : dist( gen );
			c0 = c;
			u.f( m, n, k, &alpha, a.data(), b.data(), &beta, c.data(), ly.rs, ly.cs, &data, cntx );

			std::vector<bool> inside( len, false );
			for ( dim_t i = 0; i < m; ++i )
				for ( dim_t j = 0; j < n; ++j )
				{
					const size_t ij = size_t( i * ly.rs + j * ly.cs );
					inside[ ij ] = true;
					long double s = 0, sa = 0;
					for ( dim_t p = 0; p < k; ++p )
					{
						const long double ap = a[ p * MR + i ];
						const long double t  = ap * b[ p * NR + j ];
						s += t;
						sa += std::fabs( t );
					}
					const long double cij  = c0[ ij ];
					const long double cb   = beta == T( 0 ) ? 0 : beta * cij;
					const long double want = alpha * s + cb;
					const long double tol = ( k + 2 ) * eps * ( std::fabs( alpha ) * sa + std::fabs( cb ) ) + eps;
					if ( !( std::fabs( c[ ij ] - want ) <= tol ) && fails++ < 3 )
						say( "  ", tname<T>(), " ", u.name, ": m=", m, " n=", n, " k=", k, " rs=", ly.rs, " cs=", ly.cs,
						     " beta=", beta, ": c(", i, ",", j, ")=", c[ ij ], " want ", want );
				}
			for ( size_t x = 0; x < len; ++x )
				if ( !inside[ x ] && !( c[ x ] == sentinel ) && fails++ < 3 )
					say( "  ", tname<T>(), " ", u.name, ": m=", m, " n=", n, " k=", k, " rs=", ly.rs, " cs=", ly.cs,
					     ": wrote outside the tile at ", x );
		}
	}
	return fails;
}

// Positive control: the xsimd gemmtrsm kernel without the last rank-1 update.
template <typename T, bool Lower>
void gemmtrsm_drops_last_k( dim_t m, dim_t n, dim_t k, const void* al, const void* a1x, const void* a11,
                            const void* bx1, void* b11, void* c, inc_t rs, inc_t cs, const auxinfo_t* d,
                            const cntx_t* x )
{
	using namespace bli_xsimd;
	gemmtrsm<T, xsimd::default_arch, native_shape<T>.mr, native_shape<T>.nv, native_shape<T>.ku, Lower>
		( m, n, k > 0 ? k - 1 : 0, al, a1x, a11, bx1, b11, c, rs, cs, d, x );
}

// f against g, the reference gemmtrsm kernel, which calls the gemm and trsm
// kernels of cntx. Runs every m <= MR, n <= NR, k, alpha and C storage.
// The panels are zero-padded and the padded diagonal is 1, as packm does.
// Compares all of b11 and all of C, so a write outside the tile shows too.
template <typename T>
long check_gemmtrsm( gemmtrsm_ukr_ft f, gemmtrsm_ukr_ft g, bool lower, const cntx_t* cntx )
{
	const num_t dt = dt_of<T>();
	const dim_t MR = bli_cntx_get_blksz_def_dt( dt, BLIS_MR, cntx );
	const dim_t NR = bli_cntx_get_blksz_def_dt( dt, BLIS_NR, cntx );
	std::mt19937 gen( 5 );
	std::uniform_real_distribution<T> dist( -1, 1 );
	const dim_t ks[] = { 0, 1, 5, 64 };
	const T alphas[] = { T( 1 ), T( -0.7 ) };
	const T tol = 1e3 * std::numeric_limits<T>::epsilon();
	struct layout { inc_t rs, cs; };
	const layout layouts[] = { { NR + 3, 1 }, { 1, MR + 2 }, { 2 * ( NR + 1 ) * 3, 3 } };

	long fails = 0;
	auxinfo_t data{};
	for ( const layout& ly : layouts )
	for ( dim_t k : ks )
	for ( T alpha : alphas )
	for ( dim_t m = 1; m <= MR; ++m )
	for ( dim_t n = 1; n <= NR; ++n )
	{
		std::vector<T> a1x( k * MR ), bx1( k * NR ), a11( MR * MR ), b11( MR * NR );
		for ( dim_t p = 0; p < k; ++p )
		{
			for ( dim_t i = 0; i < m; ++i ) a1x[ p * MR + i ] = dist( gen );
			for ( dim_t j = 0; j < n; ++j ) bx1[ p * NR + j ] = dist( gen );
		}
		for ( dim_t i = 0; i < MR; ++i )
		{
			for ( dim_t l = 0; l < m; ++l )
				if ( i < m && ( lower ? l < i : l > i ) ) a11[ i + l * MR ] = dist( gen );
			const T d = i < m ? T( 1.5 ) + dist( gen ) / 2 : T( 1 );
#ifdef BLIS_ENABLE_TRSM_PREINVERSION
			a11[ i + i * MR ] = 1 / d;
#else
			a11[ i + i * MR ] = d;
#endif
			for ( dim_t j = 0; j < n; ++j )
				if ( i < m ) b11[ i * NR + j ] = dist( gen );
		}
		const size_t len = size_t( ( MR - 1 ) * ly.rs + ( NR - 1 ) * ly.cs + 1 );
		std::vector<T> c1( len, T( 1234.5 ) ), c2 = c1, b1 = b11, b2 = b11;
		f( m, n, k, &alpha, a1x.data(), a11.data(), bx1.data(), b1.data(), c1.data(), ly.rs, ly.cs, &data, cntx );
		g( m, n, k, &alpha, a1x.data(), a11.data(), bx1.data(), b2.data(), c2.data(), ly.rs, ly.cs, &data, cntx );
		const auto close = [&]( T x, T y ) { return std::fabs( x - y ) <= tol * ( 1 + std::fabs( y ) ); };
		for ( size_t x = 0; x < b1.size(); ++x )
			if ( !close( b1[ x ], b2[ x ] ) && fails++ < 3 )
				say( "  ", tname<T>(), " gemmtrsm m=", m, " n=", n, " k=", k, ": b11[", x, "]=", b1[ x ], " want ", b2[ x ] );
		for ( size_t x = 0; x < len; ++x )
			if ( !close( c1[ x ], c2[ x ] ) && fails++ < 3 )
				say( "  ", tname<T>(), " gemmtrsm m=", m, " n=", n, " k=", k, " rs=", ly.rs, " cs=", ly.cs,
				     ": c[", x, "]=", c1[ x ], " want ", c2[ x ] );
	}
	return fails;
}

// Positive control: the context's packm kernel with one element changed.
packm_cxk_ker_ft control_packm = nullptr;

// The xsimd packm kernel with the reference kernel of the context as its
// fallback: the test checks it whichever kernel the context holds.
packm_cxk_ker_ft fallback_packm = nullptr;

void forward_packm( conj_t c, pack_t s, dim_t cd, dim_t cdm, dim_t cdb, dim_t n, dim_t nm, const void* k,
                    const void* a, inc_t inca, inc_t lda, void* p, inc_t ldp, const void* pr, const cntx_t* x )
{
	fallback_packm( c, s, cd, cdm, cdb, n, nm, k, a, inca, lda, p, ldp, pr, x );
}

template <typename T>
void packm_changes_one( conj_t c, pack_t s, dim_t cd, dim_t cdm, dim_t cdb, dim_t n, dim_t nm, const void* k,
                        const void* a, inc_t inca, inc_t lda, void* p, inc_t ldp, const void* pr, const cntx_t* x )
{
	control_packm( c, s, cd, cdm, cdb, n, nm, k, a, inca, lda, p, ldp, pr, x );
	if ( cd > 0 && n > 0 ) static_cast<T*>( p )[ ( n - 1 ) * ldp + cd - 1 ] += T( 1 );
}

// f against the reference packm kernel g, bit for bit, over panel widths up
// to MR + NR + 1, n across the vector boundaries, zero columns (n_max > n),
// padded panels (ldp > cdim_max) and contiguous columns, contiguous rows and
// a general stride. Cells outside the panel hold a sentinel that must survive.
template <typename T>
long check_packm( packm_cxk_ker_ft f, packm_cxk_ker_ft g, const cntx_t* cntx )
{
	const num_t dt = dt_of<T>();
	const dim_t mnr = bli_cntx_get_blksz_def_dt( dt, BLIS_MR, cntx ) + bli_cntx_get_blksz_def_dt( dt, BLIS_NR, cntx );
	constexpr dim_t L = bli_xsimd::lanes<T>;
	std::mt19937 gen( 13 );
	std::uniform_real_distribution<T> dist( -1, 1 );
	const T kappas[] = { T( 1 ), T( -0.5 ) };
	const dim_t ns[] = { 0, 1, L - 1, L, L + 1, 2 * L + 3 };
	long fails = 0;
	for ( dim_t cdim = 1; cdim <= mnr + 1; ++cdim )
	for ( dim_t pad : { 0, 3 } )
	for ( dim_t n : ns )
	for ( dim_t nx : { 0, 2 } )
	for ( int lay = 0; lay < 3; ++lay )
	for ( T kappa : kappas )
	{
		const dim_t cdim_max = cdim + pad, n_max = n + nx, ldp = cdim_max + pad;
		// columns contiguous, rows contiguous, general stride
		const inc_t inca = lay == 0 ? 1 : lay == 1 ? n + 5 : 3;
		const inc_t lda  = lay == 0 ? cdim + 2 : lay == 1 ? 1 : 3 * cdim + 1;
		std::vector<T> a( size_t( ( cdim - 1 ) * inca + std::max<dim_t>( n - 1, 0 ) * lda + 1 ) );
		for ( T& x : a ) x = dist( gen );
		std::vector<T> p1( size_t( std::max<dim_t>( n_max, 1 ) * ldp + 7 ), T( 1234.5 ) ), p2 = p1;
		f( BLIS_NO_CONJUGATE, BLIS_PACKED_PANELS, cdim, cdim_max, 1, n, n_max, &kappa, a.data(), inca, lda, p1.data(), ldp,
		   nullptr, cntx );
		g( BLIS_NO_CONJUGATE, BLIS_PACKED_PANELS, cdim, cdim_max, 1, n, n_max, &kappa, a.data(), inca, lda, p2.data(), ldp,
		   nullptr, cntx );
		for ( size_t x = 0; x < p1.size(); ++x )
			if ( !( p1[ x ] == p2[ x ] ) && fails++ < 3 )
				say( "  ", tname<T>(), " packm cdim=", cdim, " cdim_max=", cdim_max, " n=", n, " n_max=", n_max, " inca=", inca,
				     " lda=", lda, ": p[", x, "]=", p1[ x ], " want ", p2[ x ] );
	}
	return fails;
}

} // namespace

#undef  GENTCONF
#define GENTCONF( CONFIG, config ) extern "C" void PASTEMAC(cntx_init_,config,_xsimd)( cntx_t* cntx, bool force );
INSERT_GENTCONF

namespace
{

// A context of the active configuration: the reference one, the native
// one, or the native one with the xsimd kernels forced in.
enum class kind { ref, native, xsimd };

void init_cntx( cntx_t* cntx, kind k )
{
	const arch_t id = bli_arch_query_id();
	bool found = false;
#undef  GENTCONF
#define GENTCONF( CONFIG, config ) \
	if ( id == PASTECH(BLIS_ARCH_,CONFIG) ) \
	{ \
		if ( k == kind::ref ) PASTEMAC(cntx_init_,config,_ref)( cntx ); \
		else PASTEMAC(cntx_init_,config)( cntx ); \
		if ( k == kind::xsimd ) PASTEMAC(cntx_init_,config,_xsimd)( cntx, true ); \
		found = true; \
	}
	INSERT_GENTCONF
	if ( !found ) { say( "FAIL: no native context for arch ", id ); std::exit( 1 ); }
}

template <typename T>
void randomize( obj_t* x, std::mt19937& gen )
{
	std::uniform_real_distribution<T> dist( -1, 1 );
	const dim_t m = bli_obj_length( x ), n = bli_obj_width( x );
	T* p = static_cast<T*>( bli_obj_buffer( x ) );
	const inc_t rs = bli_obj_row_stride( x ), cs = bli_obj_col_stride( x );
	for ( dim_t i = 0; i < m; ++i )
		for ( dim_t j = 0; j < n; ++j )
			p[ i * rs + j * cs ] = dist( gen );
}

template <typename T>
double max_rel_diff( obj_t* x, obj_t* y )
{
	const dim_t m = bli_obj_length( x ), n = bli_obj_width( x );
	const T* p = static_cast<const T*>( bli_obj_buffer( x ) );
	const T* q = static_cast<const T*>( bli_obj_buffer( y ) );
	double num = 0, den = 0;
	for ( dim_t i = 0; i < m; ++i )
		for ( dim_t j = 0; j < n; ++j )
		{
			const double a = p[ i * bli_obj_row_stride( x ) + j * bli_obj_col_stride( x ) ];
			const double b = q[ i * bli_obj_row_stride( y ) + j * bli_obj_col_stride( y ) ];
			num = std::max( num, std::fabs( a - b ) );
			den = std::max( den, std::fabs( b ) );
		}
	return den > 0 ? num / den : num;
}

// gemm without the sup path: below the MT, NT or KT threshold of a
// dimension, sup kernels run instead of the gemm microkernel.
rntm_t* no_sup()
{
	static rntm_t r = [] { rntm_t x = BLIS_RNTM_INITIALIZER; bli_rntm_disable_l3_sup( &x ); return x; }();
	return &r;
}

// gemm through the overridden context against the native one, pointwise.
// Sizes cross the MR, NR, MC, KC and NC edges of both contexts.
template <typename T>
long check_gemm( const cntx_t* mine, const cntx_t* native )
{
	const num_t dt = dt_of<T>();
	std::mt19937 gen( 7 );
	const dim_t sizes[][ 3 ] = { { 1, 1, 1 }, { 5, 13, 3 }, { 37, 41, 300 }, { 100, 3, 77 },
	                             { 301, 257, 513 }, { 517, 1031, 129 }, { 37, 29, 2063 } };
	const trans_t ts[] = { BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE };
	const double tol = 64 * std::numeric_limits<T>::epsilon() * std::sqrt( 1031.0 );
	long fails = 0;
	obj_t alpha, beta;
	bli_obj_scalar_init_detached( dt, &alpha );
	bli_obj_scalar_init_detached( dt, &beta );
	bli_setsc( 0.75, 0.0, &alpha );
	bli_setsc( -0.5, 0.0, &beta );
	for ( auto& s : sizes )
	for ( trans_t ta : ts )
	for ( trans_t tb : ts )
	for ( int crow = 0; crow < 2; ++crow )
	{
		const dim_t m = s[ 0 ], n = s[ 1 ], k = s[ 2 ];
		obj_t a, b, c1, c2;
		const bool at = ta == BLIS_TRANSPOSE, bt = tb == BLIS_TRANSPOSE;
		bli_obj_create( dt, at ? k : m, at ? m : k, 0, 0, &a );
		bli_obj_create( dt, bt ? n : k, bt ? k : n, 0, 0, &b );
		bli_obj_create( dt, m, n, crow ? n : 1, crow ? 1 : m, &c1 );
		bli_obj_create( dt, m, n, crow ? n : 1, crow ? 1 : m, &c2 );
		randomize<T>( &a, gen );
		randomize<T>( &b, gen );
		randomize<T>( &c1, gen );
		bli_copym( &c1, &c2 );
		bli_obj_set_onlytrans( ta, &a );
		bli_obj_set_onlytrans( tb, &b );
		bli_gemm_ex( &alpha, &a, &b, &beta, &c1, mine, no_sup() );
		bli_gemm_ex( &alpha, &a, &b, &beta, &c2, native, no_sup() );
		const double d = max_rel_diff<T>( &c1, &c2 );
		if ( !( d <= tol ) && fails++ < 3 )
			say( "  ", tname<T>(), " gemm m=", m, " n=", n, " k=", k, " ta=", at, " tb=", bt, " crow=", crow,
			     ": rel diff ", d, " > ", tol );
		bli_obj_free( &a ); bli_obj_free( &b ); bli_obj_free( &c1 ); bli_obj_free( &c2 );
	}
	return fails;
}

// trsm through the xsimd context against the native one, pointwise.
template <typename T>
long check_trsm( const cntx_t* mine, const cntx_t* native )
{
	const num_t dt = dt_of<T>();
	std::mt19937 gen( 11 );
	const dim_t sizes[][ 2 ] = { { 1, 1 }, { 7, 30 }, { 61, 37 }, { 300, 129 } };
	const side_t sides[] = { BLIS_LEFT, BLIS_RIGHT };
	const uplo_t uplos[] = { BLIS_LOWER, BLIS_UPPER };
	const double tol = 1e3 * std::numeric_limits<T>::epsilon();
	long fails = 0;
	for ( auto& s : sizes )
	for ( side_t side : sides )
	for ( uplo_t uplo : uplos )
	{
		const dim_t m = s[ 0 ], n = s[ 1 ], na = side == BLIS_LEFT ? m : n;
		obj_t a, b1, b2;
		bli_obj_create( dt, na, na, 0, 0, &a );
		bli_obj_create( dt, m, n, 0, 0, &b1 );
		bli_obj_create( dt, m, n, 0, 0, &b2 );
		randomize<T>( &a, gen );
		T* pa = static_cast<T*>( bli_obj_buffer( &a ) );
		for ( dim_t i = 0; i < na; ++i ) pa[ i * ( bli_obj_col_stride( &a ) + 1 ) ] += T( na );
		bli_obj_set_struc( BLIS_TRIANGULAR, &a );
		bli_obj_set_uplo( uplo, &a );
		randomize<T>( &b1, gen );
		bli_copym( &b1, &b2 );
		bli_trsm_ex( side, &BLIS_ONE, &a, &b1, mine, nullptr );
		bli_trsm_ex( side, &BLIS_ONE, &a, &b2, native, nullptr );
		const double d = max_rel_diff<T>( &b1, &b2 );
		if ( !( d <= tol ) && fails++ < 3 )
			say( "  ", tname<T>(), " trsm m=", m, " n=", n, " side=", side, " uplo=", uplo, ": rel diff ", d, " > ", tol );
		bli_obj_free( &a ); bli_obj_free( &b1 ); bli_obj_free( &b2 );
	}
	return fails;
}

// -- level-1v and level-1f kernels --

// Ref with a call count: with unit stride, general scalars, n > 0 and no
// NaN, an xsimd level-1 kernel must not call Ref.
template <typename F>
struct rec;
template <typename... A>
struct rec<void ( * )( A... )>
{
	static inline void ( *ref )( A... ) = nullptr;
	static inline long calls = 0;
	static void f( A... a ) { ++calls; ref( a... ); }
};

// The operands of one call: vectors of n elements at stride inc, and
// columns of length n for the fused kernels.
template <typename T>
struct l1buf
{
	std::vector<T> x, y, z, w, a;
	T     rho = 0;
	dim_t idx = 0;
};

// One call of level-1 kernel id through k, on the operands of s. The fused
// kernels take b columns of A.
template <typename T>
void call_l1( ukr_t id, void_fp k, l1buf<T>& s, dim_t n, inc_t inc, dim_t len, dim_t b, const T* al, const T* be,
              const cntx_t* c )
{
	constexpr conj_t nc = BLIS_NO_CONJUGATE;
#define K( op ) reinterpret_cast<op##_ker_ft>( k )
	switch ( id )
	{
	case BLIS_ADDV_KER:      K( addv )( nc, n, s.x.data(), inc, s.y.data(), inc, c ); break;
	case BLIS_AMAXV_KER:     K( amaxv )( n, s.x.data(), inc, &s.idx, c ); break;
	case BLIS_AXPBYV_KER:    K( axpbyv )( nc, n, al, s.x.data(), inc, be, s.y.data(), inc, c ); break;
	case BLIS_AXPYV_KER:     K( axpyv )( nc, n, al, s.x.data(), inc, s.y.data(), inc, c ); break;
	case BLIS_DOTV_KER:      K( dotv )( nc, nc, n, s.x.data(), inc, s.y.data(), inc, &s.rho, c ); break;
	case BLIS_DOTXV_KER:     K( dotxv )( nc, nc, n, al, s.x.data(), inc, s.y.data(), inc, be, &s.rho, c ); break;
	case BLIS_INVSCALV_KER:  K( invscalv )( nc, n, al, s.x.data(), inc, c ); break;
	case BLIS_SCALV_KER:     K( scalv )( nc, n, al, s.x.data(), inc, c ); break;
	case BLIS_SCAL2V_KER:    K( scal2v )( nc, n, al, s.x.data(), inc, s.y.data(), inc, c ); break;
	case BLIS_SETV_KER:      K( setv )( nc, n, al, s.x.data(), inc, c ); break;
	case BLIS_SUBV_KER:      K( subv )( nc, n, s.x.data(), inc, s.y.data(), inc, c ); break;
	case BLIS_XPBYV_KER:     K( xpbyv )( nc, n, s.x.data(), inc, be, s.y.data(), inc, c ); break;
	case BLIS_AXPY2V_KER:
		K( axpy2v )( nc, nc, n, al, be, s.x.data(), inc, s.y.data(), inc, s.z.data(), inc, c ); break;
	case BLIS_DOTAXPYV_KER:
		K( dotaxpyv )( nc, nc, nc, n, al, s.x.data(), inc, s.y.data(), inc, &s.rho, s.z.data(), inc, c ); break;
	case BLIS_AXPYF_KER:
		K( axpyf )( nc, nc, n, b, al, s.a.data(), inc, len, s.x.data(), inc, s.y.data(), inc, c ); break;
	case BLIS_DOTXAXPYF_KER:
		K( dotxaxpyf )( nc, nc, nc, nc, n, b, al, s.a.data(), inc, len, s.w.data(), inc, s.x.data(), inc, be,
		                s.y.data(), inc, s.z.data(), inc, c ); break;
	default: say( "FAIL: no call for level-1 kernel ", id ); std::exit( 1 );
	}
#undef K
}

// Kernels with y = beta*y + ...: with beta == 0 they must not read y.
bool beta_y( ukr_t id )
{
	return id == BLIS_AXPBYV_KER || id == BLIS_DOTXV_KER || id == BLIS_XPBYV_KER || id == BLIS_DOTXAXPYF_KER;
}

// k against the reference kernel id of ref, pointwise, over n, stride,
// scalars 0, 1 and general, and a NaN in x. If beta_y, a beta == 0 call
// starts with NaN in y and rho, which must not propagate. Adds to *slow
// the cases with general arguments in which k called Ref. With perturb,
// k changes y[0]: a positive control.
template <typename T, typename F>
long check_l1( ukr_t id, F k, dim_t b, const cntx_t* ref, long* slow, bool perturb = false )
{
	using R = rec<F>;
	R::ref = reinterpret_cast<F>( bli_cntx_get_ukr_dt( dt_of<T>(), id, ref ) );
	std::mt19937 gen( 3 );
	std::uniform_real_distribution<T> dist( -1, 1 );
	const T eps = std::numeric_limits<T>::epsilon();
	const T qnan = std::numeric_limits<T>::quiet_NaN();
	long fails = 0;
	for ( dim_t n : { 0, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100, 257, 1000 } )
	for ( inc_t inc : { 1, 3 } )
	for ( T al : { T( 0 ), T( 1 ), T( -0.7 ) } )
	for ( T be : { T( 0 ), T( 1 ), T( -0.5 ) } )
	for ( bool nan : { false, true } )
	{
		const dim_t len = std::max<dim_t>( n, 8 ) * inc + 8;
		l1buf<T> s0;
		for ( auto* v : { &s0.x, &s0.y, &s0.z, &s0.w } ) v->resize( len );
		s0.a.resize( len * 8 );
		for ( auto* v : { &s0.x, &s0.y, &s0.z, &s0.w, &s0.a } )
			for ( T& e : *v ) e = dist( gen );
		s0.rho = dist( gen );
		if ( beta_y( id ) && be == T( 0 ) )
		{
			std::fill( s0.y.begin(), s0.y.end(), qnan );
			s0.rho = qnan;
		}
		if ( nan ) s0.x[ ( n / 2 ) * inc ] = qnan;
		l1buf<T> s1 = s0, s2 = s0;
		R::calls = 0;
		call_l1<T>( id, reinterpret_cast<void_fp>( k ), s1, n, inc, len, b, &al, &be, ref );
		call_l1<T>( id, reinterpret_cast<void_fp>( R::ref ), s2, n, inc, len, b, &al, &be, ref );
		if ( perturb && n > 0 ) s1.y[ 0 ] += T( 1e-3 );
		if ( inc == 1 && n > 0 && al == T( -0.7 ) && be == T( -0.5 ) && !nan )
			*slow += R::calls;
		const T tol = 16 * eps * T( n + 8 );
		const auto same = [&]( T u, T v ) { return ( std::isnan( u ) && std::isnan( v ) ) || std::fabs( u - v ) <= tol * ( 1 + std::fabs( v ) ); };
		bool ok = same( s1.rho, s2.rho ) && s1.idx == s2.idx;
		for ( auto m : { &l1buf<T>::x, &l1buf<T>::y, &l1buf<T>::z, &l1buf<T>::w, &l1buf<T>::a } )
			for ( size_t e = 0; e < ( s1.*m ).size(); ++e )
				ok = ok && same( ( s1.*m )[ e ], ( s2.*m )[ e ] );
		if ( !ok && fails++ < 3 )
			say( "  ", tname<T>(), " kernel ", id, ": n=", n, " inc=", inc, " alpha=", al, " beta=", be, " nan=", nan,
			     ": differs from the reference kernel" );
	}
	return fails;
}

// Runs check_l1 on every level-1v and level-1f xsimd kernel, instantiated
// here with a counted Ref, and on two positive controls.
template <typename T>
int check_l1_all( const cntx_t* ref )
{
	using A = xsimd::default_arch;
	int bad = 0;
	long slow = 0, fails = 0, checked = 0;
	// The fused kernels at the fusing factors of the reference ones.
#define L1( op, ID ) \
	++checked; \
	fails += check_l1<T>( BLIS_##ID##_KER, &bli_xsimd::op<T, A, &rec<op##_ker_ft>::f>, 1, ref, &slow );
#define L1F( op, ID, FF ) \
	++checked; \
	fails += check_l1<T>( BLIS_##ID##_KER, &bli_xsimd::op<T, A, &rec<op##_ker_ft>::f, FF>, FF, ref, &slow );
	BLI_XSIMD_L1V( L1 ) BLI_XSIMD_L1F( L1F )
#undef L1
#undef L1F
	say( tname<T>(), " level-1v/1f xsimd kernels vs reference kernels: ", checked, " checked, ",
	     fails ? "FAIL" : "pass", " (", fails, " mismatches); calls to Ref with general arguments: ", slow,
	     slow ? " FAIL" : " pass" );
	bad += fails != 0;
	bad += slow != 0;

	// Positive controls: a kernel that changes y must fail the comparison,
	// and the reference kernel itself must fail the vector-path count.
	long slow_c = 0;
	const long pc = check_l1<T>( BLIS_AXPYV_KER, &bli_xsimd::axpyv<T, A, &rec<axpyv_ker_ft>::f>, 1, ref, &slow_c, true );
	check_l1<T>( BLIS_AXPYV_KER, &rec<axpyv_ker_ft>::f, 1, ref, &slow_c );
	say( tname<T>(), " level-1 positive controls: changed result ", pc ? "caught" : "MISSED", ", reference path ",
	     slow_c ? "caught" : "MISSED" );
	bad += pc == 0;
	bad += slow_c == 0;
	return bad;
}

template <typename T>
int check_all( const cntx_t* mine, const cntx_t* native )
{
	int bad = 0;
	std::vector<ukr> us = local_ukrs<T>();
	us.insert( us.begin(), library_ukr<T>( mine, "xsimd" ) );
	for ( const ukr& u : us )
	{
		const long f = check_ukr<T>( u, mine );
		say( tname<T>(), " ", u.name, " ", u.mr, "x", u.nr, " microkernel vs scalar reference: ", f ? "FAIL" : "pass",
		     " (", f, " mismatches)" );
		bad += f != 0;
	}

	cntx_t ref;
	init_cntx( &ref, kind::ref );
	const num_t dt = dt_of<T>();
	// A transposed gemm prefers columns and leaves gemmtrsm to the reference.
	constexpr bool tr = bli_xsimd::native_transposed<T>;
	const bool     cols = !bli_cntx_get_ukr_prefs_dt( dt, BLIS_GEMM_UKR_ROW_PREF, mine );
	say( tname<T>(), " gemm of the xsimd context prefers ", cols ? "columns" : "rows", ", expected ",
	     tr ? "columns" : "rows", ": ", cols == tr ? "pass" : "FAIL" );
	bad += cols != tr;
	for ( const bool lower : { true, false } )
	{
		const ukr_t id    = lower ? BLIS_GEMMTRSM_L_UKR : BLIS_GEMMTRSM_U_UKR;
		const auto  gt    = reinterpret_cast<gemmtrsm_ukr_ft>( bli_cntx_get_ukr_dt( dt, id, mine ) );
		const auto  ref_gt = reinterpret_cast<gemmtrsm_ukr_ft>( bli_cntx_get_ukr_dt( dt, id, &ref ) );
		const long  f     = check_gemmtrsm<T>( gt, ref_gt, lower, mine );
		const long  pc    = check_gemmtrsm<T>( lower ? &gemmtrsm_drops_last_k<T, true> : &gemmtrsm_drops_last_k<T, false>,
		                                       ref_gt, lower, mine );
		say( tname<T>(), " gemmtrsm_", lower ? "l" : "u", " of the xsimd context is ", gt != ref_gt ? "xsimd" : "reference",
		     ", expected ", tr ? "reference" : "xsimd", ", vs reference: ", f ? "FAIL" : "pass", " (", f,
		     " mismatches); positive control, dropped update: ", pc ? "caught" : "MISSED" );
		bad += ( gt == ref_gt ) != tr;
		bad += f != 0;
		bad += pc == 0;
	}
	{
		// The context keeps the packm of the configuration without AVX-512, and
		// when both widths of its block are MR or NR of the reference context
		// (the vector paths).
		const auto pk     = reinterpret_cast<packm_cxk_ker_ft>( bli_cntx_get_ukr_dt( dt, BLIS_PACKM_KER, mine ) );
		const auto own_pk = reinterpret_cast<packm_cxk_ker_ft>( bli_cntx_get_ukr_dt( dt, BLIS_PACKM_KER, native ) );
		const auto ref_pk = reinterpret_cast<packm_cxk_ker_ft>( bli_cntx_get_ukr_dt( dt, BLIS_PACKM_KER, &ref ) );
		const auto fast   = [&]( dim_t w )
		{ return w == bli_cntx_get_blksz_def_dt( dt, BLIS_MR, &ref ) || w == bli_cntx_get_blksz_def_dt( dt, BLIS_NR, &ref ); };
		const bool want_own = !XSIMD_WITH_AVX512F
		                   || ( fast( bli_cntx_get_blksz_def_dt( dt, BLIS_MR, mine ) )
		                        && fast( bli_cntx_get_blksz_def_dt( dt, BLIS_NR, mine ) ) );
		fallback_packm      = ref_pk;
		const packm_cxk_ker_ft xs = &bli_xsimd::packm<T, xsimd::default_arch, &forward_packm>;
		control_packm       = xs;
		const long f        = check_packm<T>( xs, ref_pk, mine ) + check_packm<T>( pk, ref_pk, mine );
		const long pc       = check_packm<T>( &packm_changes_one<T>, ref_pk, mine );
		say( tname<T>(), " packm of the xsimd context is ", pk == own_pk ? "the configuration's" : pk == ref_pk ? "reference" : "xsimd", ", expected ",
		     want_own ? "the configuration's" : "xsimd", "; it and the xsimd packm vs reference: ", f ? "FAIL" : "pass", " (", f,
		     " mismatches); positive control, changed element: ", pc ? "caught" : "MISSED" );
		bad += ( pk == own_pk ) != want_own;
		bad += f != 0;
		bad += pc == 0;
	}
	bad += check_l1_all<T>( &ref );

	// The forced context holds the xsimd level-1 kernels. The library one
	// holds xsimd where the configuration has the reference kernel.
	long l1_ctx = 0, l1_lib = 0;
#define ID( op, ID ) BLIS_##ID##_KER,
#define IDF( op, ID, FF ) BLIS_##ID##_KER,
	for ( ukr_t id : { BLI_XSIMD_L1V( ID ) BLI_XSIMD_L1F( IDF ) } )
#undef IDF
#undef ID
	{
		void_fp x = bli_cntx_get_ukr_dt( dt, id, mine ), r = bli_cntx_get_ukr_dt( dt, id, &ref );
		void_fp n = bli_cntx_get_ukr_dt( dt, id, native );
		l1_ctx += x == r;
		l1_lib += bli_cntx_get_ukr_dt( dt, id, bli_gks_query_cntx() ) != ( n == r ? x : n );
	}
	say( tname<T>(), " level-1 kernels: xsimd in the forced context ", l1_ctx ? "FAIL" : "pass",
	     ", library picks xsimd only for reference kernels ", l1_lib ? "FAIL" : "pass" );
	bad += l1_ctx != 0;
	bad += l1_lib != 0;

	// Without the xsimd kernel, the context checks below compare native to native.
	const ukr lib = library_ukr<T>( mine, "xsimd" );
	const ukr nat = library_ukr<T>( native, "native" );
	const bool active = lib.f != nat.f;
	say( tname<T>(), " xsimd context kernel differs from native: ", active ? "yes" : "NO" );
	bad += !active;

	// bli_init() keeps a native gemm kernel and replaces a reference one.
	const bool  is_ref = nat.f == reinterpret_cast<gemm_ukr_ft>( bli_cntx_get_ukr_dt( dt, BLIS_GEMM_UKR, &ref ) );
	const auto  used   = reinterpret_cast<gemm_ukr_ft>( bli_cntx_get_ukr_dt( dt, BLIS_GEMM_UKR, bli_gks_query_cntx() ) );
	const bool  pick   = used == ( is_ref ? lib.f : nat.f );
	say( tname<T>(), " library kernel: ", used == lib.f ? "xsimd" : used == nat.f ? "native" : "other",
	     ", the configuration has a ", is_ref ? "reference" : "native", " kernel: ", pick ? "pass" : "FAIL" );
	bad += !pick;

	// With cache data (sysfs, or the Windows system call) the KC max uses all
	// L1 ways, so it exceeds KC; without it the configuration's values stay,
	// with max = def. The transposed kernel takes KC from L2, at least the
	// configuration's, with max = def and MC = the least multiple of the step
	// >= 28 elem.
	const dim_t mr     = bli_cntx_get_blksz_def_dt( dt, BLIS_MR, mine );
	const dim_t nr     = bli_cntx_get_blksz_def_dt( dt, BLIS_NR, mine );
	const dim_t mc     = bli_cntx_get_blksz_def_dt( dt, BLIS_MC, mine );
	const dim_t kc     = bli_cntx_get_blksz_def_dt( dt, BLIS_KC, mine );
	const dim_t kc_max = bli_cntx_get_blksz_max_dt( dt, BLIS_KC, mine );
	const dim_t nc     = bli_cntx_get_blksz_def_dt( dt, BLIS_NC, mine );
#ifdef _WIN32
	const bool  sysfs  = true; // GetLogicalProcessorInformationEx
	const char* geo    = "the Windows cache geometry";
#else
	const bool  sysfs  = std::ifstream( "/sys/devices/system/cpu/cpu0/cache/index0/size" ).good();
	const char* geo    = sysfs ? "the sysfs cache geometry" : "the configuration (no sysfs)";
#endif
	const dim_t step   = std::lcm( mr, nr );
	const bool  stream = sysfs && bli_xsimd::native_transposed<T>;
	const bool  bs_ok  = ( kc_max > kc ) == ( sysfs && !stream ) && ( !stream || ( mc == ( 28 * dim_t( sizeof( T ) ) + step - 1 ) / step * step
	                                                                && kc >= bli_cntx_get_blksz_def_dt( dt, BLIS_KC, native ) ) ) && mc % step == 0 && nc % step == 0;
	say( tname<T>(), " blocksizes MC ", mc, " KC ", kc, "/", kc_max, " NC ", nc, " from ",
	     geo, ": ", bs_ok ? "pass" : "FAIL" );
	bad += !bs_ok;

	// Positive controls: the check must catch a dropped rank-1 update and a
	// write outside the m x n tile.
	control_base = lib.f;
	control_mr = lib.mr;
	const long c1 = check_ukr<T>( ukr{ "drops-last-k", &drops_last_k<T>, lib.mr, lib.nr }, mine );
	const long c2 = check_ukr<T>( ukr{ "writes-outside", &writes_outside<T>, lib.mr, lib.nr }, mine );
	say( tname<T>(), " positive controls: dropped update ", c1 ? "caught" : "MISSED", ", write outside tile ",
	     c2 ? "caught" : "MISSED" );
	bad += c1 == 0;
	bad += c2 == 0;

	// Positive control for the context-level checks: the same context with
	// gemm and gemmtrsm kernels that drop a rank-1 update must fail gemm and trsm.
	cntx_t broken;
	init_cntx( &broken, kind::xsimd );
	bli_cntx_set_ukr_dt( reinterpret_cast<void_fp>( &drops_last_k<T> ), dt, BLIS_GEMM_UKR, &broken );
	bli_cntx_set_ukr_dt( reinterpret_cast<void_fp>( &gemmtrsm_drops_last_k<T, true> ), dt, BLIS_GEMMTRSM_L_UKR, &broken );
	bli_cntx_set_ukr_dt( reinterpret_cast<void_fp>( &gemmtrsm_drops_last_k<T, false> ), dt, BLIS_GEMMTRSM_U_UKR, &broken );
	const long cg = check_gemm<T>( &broken, native );
	const long ct = check_trsm<T>( &broken, native );
	bli_cntx_free( &broken );
	say( tname<T>(), " positive controls: gemm with a broken kernel ", cg ? "caught" : "MISSED",
	     ", trsm with a broken kernel ", ct ? "caught" : "MISSED" );
	bad += cg == 0;
	bad += ct == 0;

	const long g = check_gemm<T>( mine, native );
	say( tname<T>(), " gemm, xsimd context vs native context: ", g ? "FAIL" : "pass" );
	const long t = check_trsm<T>( mine, native );
	say( tname<T>(), " trsm, xsimd context vs native context: ", t ? "FAIL" : "pass" );
	bli_cntx_free( &ref );
	return bad + ( g != 0 ) + ( t != 0 );
}

using clk = std::chrono::steady_clock;

// Best of reps: the k loop on panels that stay in L1 and L2, C row-stored.
template <typename T>
double ukr_gflops( const ukr& u, const cntx_t* cntx, dim_t k )
{
	// Aligned like BLIS pack buffers: the native assembly kernels need it.
	using avec = std::vector<T, xsimd::aligned_allocator<T, 64>>;
	avec a( k * u.mr + 64, T( 0.5 ) ), b( k * u.nr + 64, T( 0.25 ) ), c( u.mr * u.nr, T( 0 ) );
	const T alpha = 1, beta = 1;
	auxinfo_t data{};
	const int calls = int( 2e8 / ( 2.0 * u.mr * u.nr * k ) ) + 1;
	double best = 1e30;
	for ( int rep = 0; rep < 7; ++rep )
	{
		const auto t0 = clk::now();
		for ( int i = 0; i < calls; ++i )
			u.f( u.mr, u.nr, k, &alpha, a.data(), b.data(), &beta, c.data(), u.nr, 1, &data, cntx );
		best = std::min( best, std::chrono::duration<double>( clk::now() - t0 ).count() );
	}
	return 2.0 * u.mr * u.nr * k * calls / best * 1e-9;
}

// Seconds of op( x ) and op( y ), best of reps, the two contexts
// alternating so that load from other processes hits both alike.
template <typename Op>
std::pair<double, double> best_of( int reps, const cntx_t* x, const cntx_t* y, Op op )
{
	double t[ 2 ] = { 1e30, 1e30 };
	for ( int rep = 0; rep < reps; ++rep )
		for ( int i = 0; i < 2; ++i )
		{
			const auto t0 = clk::now();
			op( i ? y : x );
			t[ i ] = std::min( t[ i ], std::chrono::duration<double>( clk::now() - t0 ).count() );
		}
	return { t[ 0 ], t[ 1 ] };
}

// "reference" if the native context has the reference kernel id, else
// "specialized".
const char* kind_of( num_t dt, ukr_t id, const cntx_t* native, const cntx_t* ref )
{
	return bli_cntx_get_ukr_dt( dt, id, native ) == bli_cntx_get_ukr_dt( dt, id, ref ) ? "reference" : "specialized";
}

// gemm and trsm GFLOPS, square, one thread.
template <typename T>
void bench_l3( const cntx_t* mine, const cntx_t* native )
{
	using std::setw;
	const num_t dt = dt_of<T>();
	say( "\n", tname<T>(), " gemm and trsm GFLOPS, square, best of reps" );
	for ( const cntx_t* x : { native, mine } )
		say( "  blocksizes ", x == native ? "native" : "xsimd ", ": MR ", bli_cntx_get_blksz_def_dt( dt, BLIS_MR, x ),
		     " NR ", bli_cntx_get_blksz_def_dt( dt, BLIS_NR, x ), " MC ", bli_cntx_get_blksz_def_dt( dt, BLIS_MC, x ),
		     " KC ", bli_cntx_get_blksz_def_dt( dt, BLIS_KC, x ), " NC ", bli_cntx_get_blksz_def_dt( dt, BLIS_NC, x ) );
	say( "  ", std::left, setw( 6 ), "op", std::right, setw( 6 ), "n", setw( 10 ), "native", setw( 10 ), "xsimd",
	     setw( 8 ), "ratio" );
	for ( dim_t n : { 128, 256, 512, 1024, 2048 } )
	{
		std::mt19937 gen( 3 );
		obj_t a, b, c, b0;
		for ( obj_t* o : { &a, &b, &c, &b0 } )
		{
			bli_obj_create( dt, n, n, 0, 0, o );
			randomize<T>( o, gen );
		}
		const int  reps  = n <= 512 ? 20 : 5;
		const auto gemm  = best_of( reps, native, mine,
		                            [&]( const cntx_t* x ) { bli_gemm_ex( &BLIS_ONE, &a, &b, &BLIS_ONE, &c, x, no_sup() ); } );
		// A lower triangular with a dominant diagonal; b restarts from b0.
		T* pa = static_cast<T*>( bli_obj_buffer( &a ) );
		for ( dim_t i = 0; i < n; ++i ) pa[ i * ( bli_obj_col_stride( &a ) + 1 ) ] += T( n );
		bli_obj_set_struc( BLIS_TRIANGULAR, &a );
		bli_obj_set_uplo( BLIS_LOWER, &a );
		const auto trsm = best_of( reps, native, mine, [&]( const cntx_t* x )
		{
			bli_copym( &b0, &b );
			bli_trsm_ex( BLIS_LEFT, &BLIS_ONE, &a, &b, x, nullptr );
		} );
		for ( obj_t* o : { &a, &b, &c, &b0 } ) bli_obj_free( o );
		const double f = double( n ) * n * n;
		say( "  ", std::left, setw( 6 ), "gemm", std::right, setw( 6 ), n, setw( 10 ), 2 * f / gemm.first * 1e-9,
		     setw( 10 ), 2 * f / gemm.second * 1e-9, setw( 8 ), gemm.first / gemm.second );
		say( "  ", std::left, setw( 6 ), "trsm", std::right, setw( 6 ), n, setw( 10 ), f / trsm.first * 1e-9,
		     setw( 10 ), f / trsm.second * 1e-9, setw( 8 ), trsm.first / trsm.second );
	}
}

// Nanoseconds per element of each level-1v/1f kernel; the fused kernels at
// the fusing factor of their own context, per element of A.
template <typename T>
void bench_l1( const cntx_t* mine, const cntx_t* native, const cntx_t* ref )
{
	using std::setw;
	const num_t dt = dt_of<T>();
	say( "\n", tname<T>(), " level-1v/1f ns per element, unit stride, best of 5" );
	say( "  ", std::left, setw( 11 ), "kernel", setw( 12 ), "native", std::right, setw( 8 ), "n", setw( 10 ), "native",
	     setw( 10 ), "xsimd", setw( 8 ), "ratio" );
	const auto row = [&]( const char* name, ukr_t id, bszid_t fuse )
	{
		const auto ff = [&]( const cntx_t* x ) { return fuse == BLIS_NO_PART ? dim_t( 1 ) : bli_cntx_get_blksz_def_dt( dt, fuse, x ); };
		const dim_t bmax = std::max( ff( native ), ff( mine ) );
		for ( dim_t n : { 4096, 1 << 20 } )
		{
			std::mt19937 gen( 3 );
			std::uniform_real_distribution<T> dist( -1, 1 );
			const dim_t len = n + 8;
			l1buf<T> s;
			for ( auto* v : { &s.x, &s.y, &s.z, &s.w } ) v->resize( len );
			s.a.resize( len * bmax );
			for ( auto* v : { &s.x, &s.y, &s.z, &s.w, &s.a } )
				for ( T& e : *v ) e = dist( gen );
			// alpha = beta = -1: general scalars that keep repeated calls finite.
			const T    m1    = -1;
			const long calls = 1 + long( 2e7 / double( n * bmax ) );
			const auto t     = best_of( 5, native, mine, [&]( const cntx_t* x )
			{
				const void_fp k = bli_cntx_get_ukr_dt( dt, id, x );
				for ( long i = 0; i < calls; ++i ) call_l1<T>( id, k, s, n, 1, len, ff( x ), &m1, &m1, x );
			} );
			const double tn = t.first / ( double( calls ) * n * ff( native ) ) * 1e9;
			const double tx = t.second / ( double( calls ) * n * ff( mine ) ) * 1e9;
			say( "  ", std::left, setw( 11 ), name, setw( 12 ), kind_of( dt, id, native, ref ), std::right, setw( 8 ), n,
			     setw( 10 ), tn, setw( 10 ), tx, setw( 8 ), tn / tx );
		}
	};
#define L1( op, ID ) row( #op, BLIS_##ID##_KER, BLIS_NO_PART );
#define L1F( op, ID, FF ) row( #op, BLIS_##ID##_KER, BLIS_##ID##_KER == BLIS_AXPYF_KER ? BLIS_AF : BLIS_XF );
	BLI_XSIMD_L1V( L1 ) BLI_XSIMD_L1F( L1F )
#undef L1
#undef L1F
}

// The xsimd kernels against the native ones of the configuration; the
// native ones are "specialized" or the "reference" C kernels. ratio > 1:
// xsimd is faster.
template <typename T>
void bench( const cntx_t* mine, const cntx_t* native )
{
	using std::setw;
	const num_t dt = dt_of<T>();
	cntx_t ref;
	init_cntx( &ref, kind::ref );
	std::cout << std::fixed << std::setprecision( 3 );
	say( "\n", tname<T>(), " native kernels: gemm ", kind_of( dt, BLIS_GEMM_UKR, native, &ref ), ", gemmtrsm ",
	     kind_of( dt, BLIS_GEMMTRSM_L_UKR, native, &ref ) );
	say( tname<T>(), " microkernel GFLOPS, best of 7 (k = 64, 256, 1024)" );
	for ( const ukr& u : { library_ukr<T>( native, "native" ), library_ukr<T>( mine, "xsimd" ) } )
		say( "  ", std::left, setw( 14 ), u.name, std::right, setw( 3 ), u.mr, "x", std::left, setw( 3 ), u.nr,
		     std::right, setw( 9 ), ukr_gflops<T>( u, mine, 64 ), setw( 9 ), ukr_gflops<T>( u, mine, 256 ),
		     setw( 9 ), ukr_gflops<T>( u, mine, 1024 ) );
	bench_l3<T>( mine, native );
	bench_l1<T>( mine, native, &ref );
	bli_cntx_free( &ref );
}

} // namespace

int main( int argc, char** argv )
{
	bli_init();
	cntx_t xs, native;
	init_cntx( &xs, kind::xsimd );
	init_cntx( &native, kind::native );
	const cntx_t* mine = &xs;
	say( "arch ", bli_arch_string( bli_arch_query_id() ), ", xsimd arch ", xsimd::default_arch::name(), ", ",
	     int( bli_xsimd::native_regs.vector_registers ), " vector registers; d ", bli_xsimd::native_shape<double>.mr, "x",
	     bli_xsimd::native_shape<double>.nv, "v k", bli_xsimd::native_shape<double>.ku, ", f ",
	     bli_xsimd::native_shape<float>.mr, "x", bli_xsimd::native_shape<float>.nv, "v k", bli_xsimd::native_shape<float>.ku );

	int bad = 0;
	if ( argc > 1 && std::strcmp( argv[ 1 ], "bench" ) == 0 )
	{
		bench<double>( mine, &native );
		bench<float>( mine, &native );
	}
	else
	{
		bad += check_all<double>( mine, &native );
		bad += check_all<float>( mine, &native );
		say( bad ? "FAIL" : "all checks pass" );
	}
	bli_cntx_free( &xs );
	bli_cntx_free( &native );
	bli_finalize();
	return bad ? 1 : 0;
}
