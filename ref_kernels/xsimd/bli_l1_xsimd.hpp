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

// ISA-generic level-1v and level-1f kernels for real types. copyv, swapv,
// invertv and dotxf are absent: the reference kernels ran as fast. Each one
// vectorizes the unit-stride case with general scalars and calls Ref, the
// reference kernel, for all other cases: strides, scalars 0 and 1, and
// fusing factors other than Ref's. Conjugation is a no-op on real data.

#ifndef BLIS_L1_XSIMD_HPP
#define BLIS_L1_XSIMD_HPP

#include "blis.h"

#include <cmath>

#include <poet/poet.hpp>
#include <xsimd/xsimd.hpp>

// The kernels below, as X( name, kernel id ) and, for level-1f, with the
// fusing factor of the reference kernel (ref_kernels/1f).
#define BLI_XSIMD_L1V( X ) \
	X( addv, ADDV ) X( amaxv, AMAXV ) X( axpbyv, AXPBYV ) X( axpyv, AXPYV ) X( dotv, DOTV ) X( dotxv, DOTXV ) \
	X( invscalv, INVSCALV ) X( scalv, SCALV ) X( scal2v, SCAL2V ) X( setv, SETV ) X( subv, SUBV ) \
	X( xpbyv, XPBYV ) X( axpy2v, AXPY2V ) X( dotaxpyv, DOTAXPYV )
#define BLI_XSIMD_L1F( X ) X( axpyf, AXPYF, 8 ) X( dotxaxpyf, DOTXAXPYF, 4 )

namespace bli_xsimd
{
// Internal linkage: see bli_l3_xsimd.hpp.
namespace
{

// out[i] = f( in[i]... ) for i < n, 4 vectors per step. f takes and returns
// either vectors or scalars.
template <typename T, typename Arch, typename F, typename... P>
XSIMD_INLINE void map( dim_t n, T* out, F f, const P*... in )
{
	using V = xsimd::batch<T, Arch>;
	constexpr dim_t L = V::size;
	dim_t i = 0;
	for ( ; i + 4 * L <= n; i += 4 * L )
		poet::static_for<0, 4>( [&]( auto u )
		{
			f( V::load_unaligned( in + i + u * L )... ).store_unaligned( out + i + u * L );
		} );
	for ( ; i + L <= n; i += L )
		f( V::load_unaligned( in + i )... ).store_unaligned( out + i );
	for ( ; i < n; ++i )
		out[ i ] = f( in[ i ]... );
}

// sum of x[i] * y[i], 4 accumulators: one fma does not wait for the last.
template <typename T, typename Arch>
XSIMD_INLINE T dot( dim_t n, const T* x, const T* y )
{
	using V = xsimd::batch<T, Arch>;
	constexpr dim_t L = V::size;
	V s[ 4 ] = { V( T( 0 ) ), V( T( 0 ) ), V( T( 0 ) ), V( T( 0 ) ) };
	dim_t i = 0;
	for ( ; i + 4 * L <= n; i += 4 * L )
		poet::static_for<0, 4>( [&]( auto u )
		{
			s[ u ] = xsimd::fma( V::load_unaligned( x + i + u * L ), V::load_unaligned( y + i + u * L ), s[ u ] );
		} );
	for ( ; i + L <= n; i += L )
		s[ 0 ] = xsimd::fma( V::load_unaligned( x + i ), V::load_unaligned( y + i ), s[ 0 ] );
	T r = xsimd::reduce_add( ( s[ 0 ] + s[ 1 ] ) + ( s[ 2 ] + s[ 3 ] ) );
	for ( ; i < n; ++i )
		r += x[ i ] * y[ i ];
	return r;
}

// v as B: a vector broadcast or a scalar.
template <typename B, typename T>
XSIMD_INLINE B splat( T v ) { return B( v ); }

template <typename T>
T get( const void* p ) { return *static_cast<const T*>( p ); }

template <typename T>
bool is01( T v ) { return v == T( 0 ) || v == T( 1 ); }

// -- level-1v --

template <typename T, typename Arch, auto Ref>
void addv( addv_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 || incy != 1 ) return Ref( conjx, n, x, incx, y, incy, cntx );
	map<T, Arch>( n, static_cast<T*>( y ), []( auto a, auto b ) { return b + a; },
	              static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

template <typename T, typename Arch, auto Ref>
void subv( subv_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 || incy != 1 ) return Ref( conjx, n, x, incx, y, incy, cntx );
	map<T, Arch>( n, static_cast<T*>( y ), []( auto a, auto b ) { return b - a; },
	              static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

template <typename T, typename Arch, auto Ref>
void setv( setv_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 ) return Ref( conjalpha, n, alpha, x, incx, cntx );
	const T a = get<T>( alpha );
	map<T, Arch>( n, static_cast<T*>( x ), [a]( auto v ) { return splat<decltype( v )>( a ); },
	              static_cast<const T*>( x ) );
}

template <typename T, typename Arch, auto Ref>
void scalv( scalv_params, BLIS_CNTX_PARAM )
{
	const T a = get<T>( alpha );
	if ( incx != 1 || is01( a ) ) return Ref( conjalpha, n, alpha, x, incx, cntx );
	map<T, Arch>( n, static_cast<T*>( x ), [a]( auto v ) { return splat<decltype( v )>( a ) * v; },
	              static_cast<const T*>( x ) );
}

template <typename T, typename Arch, auto Ref>
void invscalv( invscalv_params, BLIS_CNTX_PARAM )
{
	const T a = get<T>( alpha );
	if ( incx != 1 || is01( a ) ) return Ref( conjalpha, n, alpha, x, incx, cntx );
	// x * (1 / alpha), like the reference kernel built with
	// -funsafe-math-optimizations; a division per element ran 1.3-3.6x slower.
	const T ia = T( 1 ) / a;
	map<T, Arch>( n, static_cast<T*>( x ), [ia]( auto v ) { return splat<decltype( v )>( ia ) * v; },
	              static_cast<const T*>( x ) );
}

template <typename T, typename Arch, auto Ref>
void scal2v( scal2v_params, BLIS_CNTX_PARAM )
{
	const T a = get<T>( alpha );
	if ( incx != 1 || incy != 1 || is01( a ) ) return Ref( conjx, n, alpha, x, incx, y, incy, cntx );
	map<T, Arch>( n, static_cast<T*>( y ), [a]( auto v ) { return splat<decltype( v )>( a ) * v; },
	              static_cast<const T*>( x ) );
}

template <typename T, typename Arch, auto Ref>
void axpyv( axpyv_params, BLIS_CNTX_PARAM )
{
	const T a = get<T>( alpha );
	if ( incx != 1 || incy != 1 || is01( a ) ) return Ref( conjx, n, alpha, x, incx, y, incy, cntx );
	map<T, Arch>( n, static_cast<T*>( y ),
	              [a]( auto u, auto v ) { return xsimd::fma( splat<decltype( u )>( a ), u, v ); },
	              static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

template <typename T, typename Arch, auto Ref>
void xpbyv( xpbyv_params, BLIS_CNTX_PARAM )
{
	const T b = get<T>( beta );
	if ( incx != 1 || incy != 1 || is01( b ) ) return Ref( conjx, n, x, incx, beta, y, incy, cntx );
	map<T, Arch>( n, static_cast<T*>( y ),
	              [b]( auto u, auto v ) { return xsimd::fma( splat<decltype( u )>( b ), v, u ); },
	              static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

template <typename T, typename Arch, auto Ref>
void axpbyv( axpbyv_params, BLIS_CNTX_PARAM )
{
	const T a = get<T>( alpha ), b = get<T>( beta );
	if ( incx != 1 || incy != 1 || is01( a ) || is01( b ) )
		return Ref( conjx, n, alpha, x, incx, beta, y, incy, cntx );
	map<T, Arch>( n, static_cast<T*>( y ),
	              [a, b]( auto u, auto v ) { using B = decltype( u ); return xsimd::fma( splat<B>( a ), u, splat<B>( b ) * v ); },
	              static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

template <typename T, typename Arch, auto Ref>
void dotv( dotv_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 || incy != 1 || n <= 0 ) return Ref( conjx, conjy, n, x, incx, y, incy, rho, cntx );
	T& r = *static_cast<T*>( rho );
	r = dot<T, Arch>( n, static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

template <typename T, typename Arch, auto Ref>
void dotxv( dotxv_params, BLIS_CNTX_PARAM )
{
	const T a = get<T>( alpha ), b = get<T>( beta );
	if ( incx != 1 || incy != 1 || n <= 0 || a == T( 0 ) )
		return Ref( conjx, conjy, n, alpha, x, incx, y, incy, beta, rho, cntx );
	T& r = *static_cast<T*>( rho );
	r = b == T( 0 ) ? T( 0 ) : b * r; // beta == 0 must not read rho
	r += a * dot<T, Arch>( n, static_cast<const T*>( x ), static_cast<const T*>( y ) );
}

// The first index of the largest |x[i]|. Ref returns the first NaN instead,
// so a vector with a NaN goes to Ref.
template <typename T, typename Arch, auto Ref>
void amaxv( amaxv_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 || n <= 0 ) return Ref( n, x, incx, index, cntx );
	using V = xsimd::batch<T, Arch>;
	constexpr dim_t L = V::size;
	const T* p = static_cast<const T*>( x );
	V m( T( -1 ) );
	xsimd::batch_bool<T, Arch> nan( false );
	dim_t i = 0;
	for ( ; i + L <= n; i += L )
	{
		const V v = xsimd::abs( V::load_unaligned( p + i ) );
		nan = nan || xsimd::isnan( v );
		m = xsimd::select( v > m, v, m );
	}
	// Not xsimd::reduce_max: clang 23 drops lane 1 of its AVX-512 double
	// form (clang 19-22 do not).
	alignas( Arch::alignment() ) T lane[ L ];
	m.store_aligned( lane );
	T mx = lane[ 0 ];
	for ( dim_t j = 1; j < L; ++j ) mx = lane[ j ] > mx ? lane[ j ] : mx;
	for ( ; i < n; ++i )
	{
		const T v = std::abs( p[ i ] );
		if ( std::isnan( v ) ) return Ref( n, x, incx, index, cntx );
		mx = v > mx ? v : mx;
	}
	if ( xsimd::any( nan ) ) return Ref( n, x, incx, index, cntx );
	for ( i = 0; i < n && std::abs( p[ i ] ) != mx; ++i ) {}
	if ( i == n ) return Ref( n, x, incx, index, cntx );
	*index = i;
}

// -- level-1f --

template <typename T, typename Arch, auto Ref>
void axpy2v( axpy2v_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 || incy != 1 || incz != 1 )
		return Ref( conjx, conjy, n, alphax, alphay, x, incx, y, incy, z, incz, cntx );
	const T ax = get<T>( alphax ), ay = get<T>( alphay );
	map<T, Arch>( n, static_cast<T*>( z ),
	              [ax, ay]( auto u, auto v, auto w )
	              {
		              using B = decltype( u );
		              return xsimd::fma( splat<B>( ay ), v, xsimd::fma( splat<B>( ax ), u, w ) );
	              },
	              static_cast<const T*>( x ), static_cast<const T*>( y ), static_cast<const T*>( z ) );
}

// rho = x . y and z += alpha * x in one pass over x.
template <typename T, typename Arch, auto Ref>
void dotaxpyv( dotaxpyv_params, BLIS_CNTX_PARAM )
{
	if ( incx != 1 || incy != 1 || incz != 1 || m <= 0 )
		return Ref( conjxt, conjx, conjy, m, alpha, x, incx, y, incy, rho, z, incz, cntx );
	using V = xsimd::batch<T, Arch>;
	constexpr dim_t L = V::size;
	const T* px = static_cast<const T*>( x );
	const T* py = static_cast<const T*>( y );
	T*       pz = static_cast<T*>( z );
	const T  a  = get<T>( alpha );
	const V  av( a );
	V s[ 2 ] = { V( T( 0 ) ), V( T( 0 ) ) };
	dim_t i = 0;
	for ( ; i + 2 * L <= m; i += 2 * L )
		poet::static_for<0, 2>( [&]( auto u )
		{
			const V xv = V::load_unaligned( px + i + u * L );
			s[ u ] = xsimd::fma( xv, V::load_unaligned( py + i + u * L ), s[ u ] );
			xsimd::fma( av, xv, V::load_unaligned( pz + i + u * L ) ).store_unaligned( pz + i + u * L );
		} );
	T r = xsimd::reduce_add( s[ 0 ] + s[ 1 ] );
	for ( ; i < m; ++i )
	{
		r += px[ i ] * py[ i ];
		pz[ i ] += a * px[ i ];
	}
	T& out = *static_cast<T*>( rho );
	out = r;
}

// y += alpha * A x for FF columns of A, one pass over y.
template <typename T, typename Arch, auto Ref, int FF>
void axpyf( axpyf_params, BLIS_CNTX_PARAM )
{
	if ( inca != 1 || incx != 1 || incy != 1 || b_n != FF || m <= 0 )
		return Ref( conja, conjx, m, b_n, alpha, a, inca, lda, x, incx, y, incy, cntx );
	using V = xsimd::batch<T, Arch>;
	constexpr dim_t L = V::size;
	const T* pa = static_cast<const T*>( a );
	const T* px = static_cast<const T*>( x );
	T*       py = static_cast<T*>( y );
	T ax[ FF ];
	for ( int j = 0; j < FF; ++j ) ax[ j ] = get<T>( alpha ) * px[ j ];
	dim_t i = 0;
	for ( ; i + L <= m; i += L )
	{
		V v = V::load_unaligned( py + i );
		poet::static_for<0, FF>( [&]( auto j ) { v = xsimd::fma( V( ax[ j ] ), V::load_unaligned( pa + i + j * lda ), v ); } );
		v.store_unaligned( py + i );
	}
	for ( ; i < m; ++i )
		for ( int j = 0; j < FF; ++j )
			py[ i ] += ax[ j ] * pa[ i + j * lda ];
}

// r[j] = A(:,j) . w and z += A ax for FF columns of A, one pass over A.
template <typename T, typename Arch, int FF>
XSIMD_INLINE void dotf( dim_t m, const T* pa, inc_t lda, const T* w, const T* ax, T* z, T* r )
{
	using V = xsimd::batch<T, Arch>;
	constexpr dim_t L = V::size;
	V s[ FF ];
	for ( int j = 0; j < FF; ++j ) s[ j ] = V( T( 0 ) );
	dim_t i = 0;
	for ( ; i + L <= m; i += L )
	{
		const V wv = V::load_unaligned( w + i );
		V zv = V::load_unaligned( z + i );
		poet::static_for<0, FF>( [&]( auto j )
		{
			const V aj = V::load_unaligned( pa + i + j * lda );
			s[ j ] = xsimd::fma( aj, wv, s[ j ] );
			zv = xsimd::fma( V( ax[ j ] ), aj, zv );
		} );
		zv.store_unaligned( z + i );
	}
	for ( int j = 0; j < FF; ++j ) r[ j ] = xsimd::reduce_add( s[ j ] );
	for ( ; i < m; ++i )
		for ( int j = 0; j < FF; ++j )
		{
			r[ j ] += pa[ i + j * lda ] * w[ i ];
			z[ i ] += ax[ j ] * pa[ i + j * lda ];
		}
}

// y = beta * y + alpha * A^T w and z += alpha * A x, one pass over A.
template <typename T, typename Arch, auto Ref, int FF>
void dotxaxpyf( dotxaxpyf_params, BLIS_CNTX_PARAM )
{
	const T al = get<T>( alpha ), be = get<T>( beta );
	if ( inca != 1 || incw != 1 || incx != 1 || incy != 1 || incz != 1 || b_n != FF || m <= 0 || al == T( 0 ) )
		return Ref( conjat, conja, conjw, conjx, m, b_n, alpha, a, inca, lda, w, incw, x, incx, beta, y, incy, z, incz, cntx );
	const T* px = static_cast<const T*>( x );
	T ax[ FF ], r[ FF ];
	for ( int j = 0; j < FF; ++j ) ax[ j ] = al * px[ j ];
	dotf<T, Arch, FF>( m, static_cast<const T*>( a ), lda, static_cast<const T*>( w ), ax, static_cast<T*>( z ), r );
	T* py = static_cast<T*>( y );
	for ( int j = 0; j < FF; ++j )
		py[ j ] = ( be == T( 0 ) ? T( 0 ) : be * py[ j ] ) + al * r[ j ];
}

} // namespace
} // namespace bli_xsimd

#endif
