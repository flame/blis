/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2016 - 2019, Advanced Micro Devices, Inc.
   Copyright (C) 2018, The University of Texas at Austin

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

#include "immintrin.h"
#include "blis.h"

/* Union data structure to access AVX registers
   One 256-bit AVX register holds 8 SP elements. */
typedef union
{
	__m256  v;
	float   f[8] __attribute__((aligned(64)));
} v8sf_t;

/* Union data structure to access AVX registers
*  One 256-bit AVX register holds 4 DP elements. */
typedef union
{
	__m256d v;
	double  d[4] __attribute__((aligned(64)));
} v4df_t;

// -----------------------------------------------------------------------------

void bli_sdotv_zen_int
     (
             conj_t  conjx,
             conj_t  conjy,
             dim_t   n,
       const void*   x0, inc_t incx,
       const void*   y0, inc_t incy,
             void*   rho0,
       const cntx_t* cntx
     )
{
	const float*  x   = x0;
	const float*  y   = y0;
	      float*  rho = rho0;

	const dim_t      n_elem_per_reg = 8;
	const dim_t      n_iter_unroll  = 4;

	dim_t            i;
	dim_t            n_viter;
	dim_t            n_left;

	float            rho_l;

	v8sf_t           rho0v, rho1v, rho2v, rho3v;
	v8sf_t           x0v, y0v;
	v8sf_t           x1v, y1v;
	v8sf_t           x2v, y2v;
	v8sf_t           x3v, y3v;

	// If the vector dimension is zero, set rho to zero and return early.
	if ( bli_zero_dim1( n ) )
	{
		PASTEMAC(s,set0s)( *rho );
		return;
	}

	// Use the unrolling factor and the number of elements per register
	// to compute the number of vectorized and leftover iterations.
	n_viter = ( n ) / ( n_elem_per_reg * n_iter_unroll );
	n_left  = ( n ) % ( n_elem_per_reg * n_iter_unroll );

	// If there is anything that would interfere with our use of contiguous
	// vector loads/stores, override n_viter and n_left to use scalar code
	// for all iterations.
	if ( incx != 1 || incy != 1 )
	{
		n_viter = 0;
		n_left  = n;
	}

	// Initialize local pointers.
	const float* restrict xp = x;
	const float* restrict yp = y;

	// Initialize the local scalar rho1 to zero.
	PASTEMAC(s,set0s)( rho_l );

	// Initialize the unrolled iterations' rho vectors to zero.
	rho0v.v = _mm256_setzero_ps();
	rho1v.v = _mm256_setzero_ps();
	rho2v.v = _mm256_setzero_ps();
	rho3v.v = _mm256_setzero_ps();

	for ( i = 0; i < n_viter; ++i )
	{
		// Load the x and y input vector elements.
		x0v.v = _mm256_loadu_ps( xp + 0*n_elem_per_reg );
		y0v.v = _mm256_loadu_ps( yp + 0*n_elem_per_reg );

		x1v.v = _mm256_loadu_ps( xp + 1*n_elem_per_reg );
		y1v.v = _mm256_loadu_ps( yp + 1*n_elem_per_reg );

		x2v.v = _mm256_loadu_ps( xp + 2*n_elem_per_reg );
		y2v.v = _mm256_loadu_ps( yp + 2*n_elem_per_reg );

		x3v.v = _mm256_loadu_ps( xp + 3*n_elem_per_reg );
		y3v.v = _mm256_loadu_ps( yp + 3*n_elem_per_reg );

		// Compute the element-wise product of the x and y vectors,
		// storing in the corresponding rho vectors.
		rho0v.v = _mm256_fmadd_ps( x0v.v, y0v.v, rho0v.v );
		rho1v.v = _mm256_fmadd_ps( x1v.v, y1v.v, rho1v.v );
		rho2v.v = _mm256_fmadd_ps( x2v.v, y2v.v, rho2v.v );
		rho3v.v = _mm256_fmadd_ps( x3v.v, y3v.v, rho3v.v );

		xp += ( n_elem_per_reg * n_iter_unroll );
		yp += ( n_elem_per_reg * n_iter_unroll );
	}

	// Accumulate the unrolled rho vectors into a single vector.
	rho0v.v += rho1v.v;
	rho0v.v += rho2v.v;
	rho0v.v += rho3v.v;

	// Accumulate the final rho vector into a single scalar result.
	rho_l += rho0v.f[0] + rho0v.f[1] + rho0v.f[2] + rho0v.f[3] +
	         rho0v.f[4] + rho0v.f[5] + rho0v.f[6] + rho0v.f[7];

	// Issue vzeroupper instruction to clear upper lanes of ymm registers.
	// This avoids a performance penalty caused by false dependencies when
	// transitioning from from AVX to SSE instructions (which may occur
	// as soon as the n_left cleanup loop below if BLIS is compiled with
	// -mfpmath=sse).
	_mm256_zeroupper();

	// If there are leftover iterations, perform them with scalar code.
	for ( i = 0; i < n_left; ++i )
	{
		const float x0c = *xp;
		const float y0c = *yp;

		rho_l += x0c * y0c;

		xp += incx;
		yp += incy;
	}

	// Copy the final result into the output variable.
	PASTEMAC(s,copys)( rho_l, *rho );
}

// -----------------------------------------------------------------------------

void bli_ddotv_zen_int
     (
             conj_t  conjx,
             conj_t  conjy,
             dim_t   n,
       const void*   x0, inc_t incx,
       const void*   y0, inc_t incy,
             void*   rho0,
       const cntx_t* cntx
     )
{
	const double* x   = x0;
	const double* y   = y0;
	      double* rho = rho0;

	const dim_t      n_elem_per_reg = 4;
	const dim_t      n_iter_unroll  = 4;

	dim_t            i;
	dim_t            n_viter;
	dim_t            n_left;

	double           rho_l;

	v4df_t           rho0v, rho1v, rho2v, rho3v;
	v4df_t           x0v, y0v;
	v4df_t           x1v, y1v;
	v4df_t           x2v, y2v;
	v4df_t           x3v, y3v;

	// If the vector dimension is zero, set rho to zero and return early.
	if ( bli_zero_dim1( n ) )
	{
		PASTEMAC(d,set0s)( *rho );
		return;
	}

	// Use the unrolling factor and the number of elements per register
	// to compute the number of vectorized and leftover iterations.
	n_viter = ( n ) / ( n_elem_per_reg * n_iter_unroll );
	n_left  = ( n ) % ( n_elem_per_reg * n_iter_unroll );

	// If there is anything that would interfere with our use of contiguous
	// vector loads/stores, override n_viter and n_left to use scalar code
	// for all iterations.
	if ( incx != 1 || incy != 1 )
	{
		n_viter = 0;
		n_left  = n;
	}

	// Initialize local pointers.
	const double* restrict xp = x;
	const double* restrict yp = y;

	// Initialize the local scalar rho1 to zero.
	PASTEMAC(d,set0s)( rho_l );

	// Initialize the unrolled iterations' rho vectors to zero.
	rho0v.v = _mm256_setzero_pd();
	rho1v.v = _mm256_setzero_pd();
	rho2v.v = _mm256_setzero_pd();
	rho3v.v = _mm256_setzero_pd();

	for ( i = 0; i < n_viter; ++i )
	{
		// Load the x and y input vector elements.
		x0v.v = _mm256_loadu_pd( xp + 0*n_elem_per_reg );
		y0v.v = _mm256_loadu_pd( yp + 0*n_elem_per_reg );

		x1v.v = _mm256_loadu_pd( xp + 1*n_elem_per_reg );
		y1v.v = _mm256_loadu_pd( yp + 1*n_elem_per_reg );

		x2v.v = _mm256_loadu_pd( xp + 2*n_elem_per_reg );
		y2v.v = _mm256_loadu_pd( yp + 2*n_elem_per_reg );

		x3v.v = _mm256_loadu_pd( xp + 3*n_elem_per_reg );
		y3v.v = _mm256_loadu_pd( yp + 3*n_elem_per_reg );

		// Compute the element-wise product of the x and y vectors,
		// storing in the corresponding rho vectors.
		rho0v.v = _mm256_fmadd_pd( x0v.v, y0v.v, rho0v.v );
		rho1v.v = _mm256_fmadd_pd( x1v.v, y1v.v, rho1v.v );
		rho2v.v = _mm256_fmadd_pd( x2v.v, y2v.v, rho2v.v );
		rho3v.v = _mm256_fmadd_pd( x3v.v, y3v.v, rho3v.v );

		xp += ( n_elem_per_reg * n_iter_unroll );
		yp += ( n_elem_per_reg * n_iter_unroll );
	}

	// Accumulate the unrolled rho vectors into a single vector.
	rho0v.v += rho1v.v;
	rho0v.v += rho2v.v;
	rho0v.v += rho3v.v;

	// Accumulate the final rho vector into a single scalar result.
	rho_l += rho0v.d[0] + rho0v.d[1] + rho0v.d[2] + rho0v.d[3];

	// Issue vzeroupper instruction to clear upper lanes of ymm registers.
	// This avoids a performance penalty caused by false dependencies when
	// transitioning from from AVX to SSE instructions (which may occur
	// as soon as the n_left cleanup loop below if BLIS is compiled with
	// -mfpmath=sse).
	_mm256_zeroupper();

	// If there are leftover iterations, perform them with scalar code.
	for ( i = 0; i < n_left; ++i )
	{
		const double x0c = *xp;
		const double y0c = *yp;

		rho_l += x0c * y0c;

		xp += incx;
		yp += incy;
	}

	// Copy the final result into the output variable.
	PASTEMAC(d,copys)( rho_l, *rho );
}

// -----------------------------------------------------------------------------

void bli_cdotv_zen_int
     (
             conj_t  conjx,
             conj_t  conjy,
             dim_t   n,
       const void*   x0, inc_t incx,
       const void*   y0, inc_t incy,
             void*   rho0,
       const cntx_t* cntx
     )
{
	( void )cntx;

	const scomplex* x   = x0;
	const scomplex* y   = y0;
	      scomplex* rho = rho0;

	if ( bli_zero_dim1( n ) )
	{
		bli_cset0s( *rho );
		return;
	}

	conj_t conjx_use = conjx;

	/* If y must be conjugated, toggle effective conjugation of x and
	   conjugate the final dot product once after the reduction. */
	if ( bli_is_conj( conjy ) )
		bli_toggle_conj( &conjx_use );

	float dot_re = 0.0f;
	float dot_im = 0.0f;

	if ( incx == 1 && incy == 1 )
	{
		const float* xp = ( const float* )x;
		const float* yp = ( const float* )y;

		dim_t i = 0;

#if defined( __AVX512F__ )
		const dim_t n_elem_per_reg = 8;  /* 8 scomplex = 16 floats per zmm */
		const dim_t n_iter_unroll  = 4;
		const dim_t step           = n_elem_per_reg * n_iter_unroll;

		if ( n >= n_elem_per_reg )
		{
			__m512 r0 = _mm512_setzero_ps();
			__m512 r1 = _mm512_setzero_ps();
			__m512 r2 = _mm512_setzero_ps();
			__m512 r3 = _mm512_setzero_ps();
			__m512 i0 = _mm512_setzero_ps();
			__m512 i1 = _mm512_setzero_ps();
			__m512 i2 = _mm512_setzero_ps();
			__m512 i3 = _mm512_setzero_ps();

			for ( ; i + step <= n; i += step )
			{
				const __m512 x0v = _mm512_loadu_ps( xp + 0 );
				const __m512 y0v = _mm512_loadu_ps( yp + 0 );
				r0 = _mm512_fmadd_ps( x0v, y0v, r0 );
				i0 = _mm512_fmadd_ps( x0v, _mm512_permute_ps( y0v, 0xB1 ), i0 );

				const __m512 x1v = _mm512_loadu_ps( xp + 16 );
				const __m512 y1v = _mm512_loadu_ps( yp + 16 );
				r1 = _mm512_fmadd_ps( x1v, y1v, r1 );
				i1 = _mm512_fmadd_ps( x1v, _mm512_permute_ps( y1v, 0xB1 ), i1 );

				const __m512 x2v = _mm512_loadu_ps( xp + 32 );
				const __m512 y2v = _mm512_loadu_ps( yp + 32 );
				r2 = _mm512_fmadd_ps( x2v, y2v, r2 );
				i2 = _mm512_fmadd_ps( x2v, _mm512_permute_ps( y2v, 0xB1 ), i2 );

				const __m512 x3v = _mm512_loadu_ps( xp + 48 );
				const __m512 y3v = _mm512_loadu_ps( yp + 48 );
				r3 = _mm512_fmadd_ps( x3v, y3v, r3 );
				i3 = _mm512_fmadd_ps( x3v, _mm512_permute_ps( y3v, 0xB1 ), i3 );

				xp += 64;
				yp += 64;
			}

			for ( ; i + n_elem_per_reg <= n; i += n_elem_per_reg )
			{
				const __m512 xv = _mm512_loadu_ps( xp );
				const __m512 yv = _mm512_loadu_ps( yp );
				r0 = _mm512_fmadd_ps( xv, yv, r0 );
				i0 = _mm512_fmadd_ps( xv, _mm512_permute_ps( yv, 0xB1 ), i0 );

				xp += 16;
				yp += 16;
			}

			r0 = _mm512_add_ps( _mm512_add_ps( r0, r1 ), _mm512_add_ps( r2, r3 ) );
			i0 = _mm512_add_ps( _mm512_add_ps( i0, i1 ), _mm512_add_ps( i2, i3 ) );

			__m256 r256 = _mm256_add_ps( _mm512_castps512_ps256( r0 ), _mm512_extractf32x8_ps( r0, 1 ) );
			__m256 i256 = _mm256_add_ps( _mm512_castps512_ps256( i0 ), _mm512_extractf32x8_ps( i0, 1 ) );
			__m128 r128 = _mm_add_ps( _mm256_castps256_ps128( r256 ), _mm256_extractf128_ps( r256, 1 ) );
			__m128 i128 = _mm_add_ps( _mm256_castps256_ps128( i256 ), _mm256_extractf128_ps( i256, 1 ) );
			r128 = _mm_add_ps( r128, _mm_movehl_ps( r128, r128 ) );
			i128 = _mm_add_ps( i128, _mm_movehl_ps( i128, i128 ) );

			_mm256_zeroupper();

			const float sr = _mm_cvtss_f32( r128 );
			const float si = _mm_cvtss_f32( _mm_shuffle_ps( r128, r128, 1 ) );
			const float tr = _mm_cvtss_f32( i128 );
			const float ti = _mm_cvtss_f32( _mm_shuffle_ps( i128, i128, 1 ) );

			if ( bli_is_conj( conjx_use ) )
			{
				dot_re = sr + si;
				dot_im = tr - ti;
			}
			else
			{
				dot_re = sr - si;
				dot_im = tr + ti;
			}
		}
#else
		const dim_t n_elem_per_reg = 4;  /* 4 scomplex = 8 floats per ymm */
		const dim_t n_iter_unroll  = 4;
		const dim_t step           = n_elem_per_reg * n_iter_unroll;

		if ( n >= n_elem_per_reg )
		{
			__m256 r0 = _mm256_setzero_ps();
			__m256 r1 = _mm256_setzero_ps();
			__m256 r2 = _mm256_setzero_ps();
			__m256 r3 = _mm256_setzero_ps();
			__m256 i0 = _mm256_setzero_ps();
			__m256 i1 = _mm256_setzero_ps();
			__m256 i2 = _mm256_setzero_ps();
			__m256 i3 = _mm256_setzero_ps();

			for ( ; i + step <= n; i += step )
			{
				const __m256 x0v = _mm256_loadu_ps( xp + 0 );
				const __m256 y0v = _mm256_loadu_ps( yp + 0 );
				r0 = _mm256_fmadd_ps( x0v, y0v, r0 );
				i0 = _mm256_fmadd_ps( x0v, _mm256_permute_ps( y0v, 0xB1 ), i0 );

				const __m256 x1v = _mm256_loadu_ps( xp + 8 );
				const __m256 y1v = _mm256_loadu_ps( yp + 8 );
				r1 = _mm256_fmadd_ps( x1v, y1v, r1 );
				i1 = _mm256_fmadd_ps( x1v, _mm256_permute_ps( y1v, 0xB1 ), i1 );

				const __m256 x2v = _mm256_loadu_ps( xp + 16 );
				const __m256 y2v = _mm256_loadu_ps( yp + 16 );
				r2 = _mm256_fmadd_ps( x2v, y2v, r2 );
				i2 = _mm256_fmadd_ps( x2v, _mm256_permute_ps( y2v, 0xB1 ), i2 );

				const __m256 x3v = _mm256_loadu_ps( xp + 24 );
				const __m256 y3v = _mm256_loadu_ps( yp + 24 );
				r3 = _mm256_fmadd_ps( x3v, y3v, r3 );
				i3 = _mm256_fmadd_ps( x3v, _mm256_permute_ps( y3v, 0xB1 ), i3 );

				xp += 32;
				yp += 32;
			}

			for ( ; i + n_elem_per_reg <= n; i += n_elem_per_reg )
			{
				const __m256 xv = _mm256_loadu_ps( xp );
				const __m256 yv = _mm256_loadu_ps( yp );
				r0 = _mm256_fmadd_ps( xv, yv, r0 );
				i0 = _mm256_fmadd_ps( xv, _mm256_permute_ps( yv, 0xB1 ), i0 );

				xp += 8;
				yp += 8;
			}

			r0 = _mm256_add_ps( _mm256_add_ps( r0, r1 ), _mm256_add_ps( r2, r3 ) );
			i0 = _mm256_add_ps( _mm256_add_ps( i0, i1 ), _mm256_add_ps( i2, i3 ) );

			v8sf_t rv, iv;
			rv.v = r0;
			iv.v = i0;

			_mm256_zeroupper();

			const float sr = ( rv.f[0] + rv.f[2] ) + ( rv.f[4] + rv.f[6] );
			const float si = ( rv.f[1] + rv.f[3] ) + ( rv.f[5] + rv.f[7] );
			const float tr = ( iv.f[0] + iv.f[2] ) + ( iv.f[4] + iv.f[6] );
			const float ti = ( iv.f[1] + iv.f[3] ) + ( iv.f[5] + iv.f[7] );

			if ( bli_is_conj( conjx_use ) )
			{
				dot_re = sr + si;
				dot_im = tr - ti;
			}
			else
			{
				dot_re = sr - si;
				dot_im = tr + ti;
			}
		}
#endif

		if ( bli_is_conj( conjx_use ) )
		{
			for ( ; i < n; ++i )
			{
				const float xr = x[i].real;
				const float xi = x[i].imag;
				const float yr = y[i].real;
				const float yi = y[i].imag;
				dot_re += xr * yr + xi * yi;
				dot_im += xr * yi - xi * yr;
			}
		}
		else
		{
			for ( ; i < n; ++i )
			{
				const float xr = x[i].real;
				const float xi = x[i].imag;
				const float yr = y[i].real;
				const float yi = y[i].imag;
				dot_re += xr * yr - xi * yi;
				dot_im += xr * yi + xi * yr;
			}
		}
	}
	else
	{
		if ( bli_is_conj( conjx_use ) )
		{
			for ( dim_t i = 0; i < n; ++i )
			{
				const float xr = x->real;
				const float xi = x->imag;
				const float yr = y->real;
				const float yi = y->imag;
				dot_re += xr * yr + xi * yi;
				dot_im += xr * yi - xi * yr;
				x += incx;
				y += incy;
			}
		}
		else
		{
			for ( dim_t i = 0; i < n; ++i )
			{
				const float xr = x->real;
				const float xi = x->imag;
				const float yr = y->real;
				const float yi = y->imag;
				dot_re += xr * yr - xi * yi;
				dot_im += xr * yi + xi * yr;
				x += incx;
				y += incy;
			}
		}
	}

	if ( bli_is_conj( conjy ) )
		dot_im = -dot_im;

	rho->real = dot_re;
	rho->imag = dot_im;
}

// -----------------------------------------------------------------------------

void bli_zdotv_zen_int
     (
             conj_t  conjx,
             conj_t  conjy,
             dim_t   n,
       const void*   x0, inc_t incx,
       const void*   y0, inc_t incy,
             void*   rho0,
       const cntx_t* cntx
     )
{
	( void )cntx;

	const dcomplex* x   = x0;
	const dcomplex* y   = y0;
	      dcomplex* rho = rho0;

	if ( bli_zero_dim1( n ) )
	{
		bli_zset0s( *rho );
		return;
	}

	conj_t conjx_use = conjx;

	/* If y must be conjugated, toggle effective conjugation of x and
	   conjugate the final dot product once after the reduction. */
	if ( bli_is_conj( conjy ) )
		bli_toggle_conj( &conjx_use );

	double dot_re = 0.0;
	double dot_im = 0.0;

	if ( incx == 1 && incy == 1 )
	{
		const double* xp = ( const double* )x;
		const double* yp = ( const double* )y;

		dim_t i = 0;

#if defined( __AVX512F__ )
		const dim_t n_elem_per_reg = 4;  /* 4 dcomplex = 8 doubles per zmm */
		const dim_t n_iter_unroll  = 4;
		const dim_t step           = n_elem_per_reg * n_iter_unroll;

		if ( n >= n_elem_per_reg )
		{
			__m512d r0 = _mm512_setzero_pd();
			__m512d r1 = _mm512_setzero_pd();
			__m512d r2 = _mm512_setzero_pd();
			__m512d r3 = _mm512_setzero_pd();
			__m512d i0 = _mm512_setzero_pd();
			__m512d i1 = _mm512_setzero_pd();
			__m512d i2 = _mm512_setzero_pd();
			__m512d i3 = _mm512_setzero_pd();

			for ( ; i + step <= n; i += step )
			{
				const __m512d x0v = _mm512_loadu_pd( xp + 0 );
				const __m512d y0v = _mm512_loadu_pd( yp + 0 );
				r0 = _mm512_fmadd_pd( x0v, y0v, r0 );
				i0 = _mm512_fmadd_pd( x0v, _mm512_permute_pd( y0v, 0x55 ), i0 );

				const __m512d x1v = _mm512_loadu_pd( xp + 8 );
				const __m512d y1v = _mm512_loadu_pd( yp + 8 );
				r1 = _mm512_fmadd_pd( x1v, y1v, r1 );
				i1 = _mm512_fmadd_pd( x1v, _mm512_permute_pd( y1v, 0x55 ), i1 );

				const __m512d x2v = _mm512_loadu_pd( xp + 16 );
				const __m512d y2v = _mm512_loadu_pd( yp + 16 );
				r2 = _mm512_fmadd_pd( x2v, y2v, r2 );
				i2 = _mm512_fmadd_pd( x2v, _mm512_permute_pd( y2v, 0x55 ), i2 );

				const __m512d x3v = _mm512_loadu_pd( xp + 24 );
				const __m512d y3v = _mm512_loadu_pd( yp + 24 );
				r3 = _mm512_fmadd_pd( x3v, y3v, r3 );
				i3 = _mm512_fmadd_pd( x3v, _mm512_permute_pd( y3v, 0x55 ), i3 );

				xp += 32;
				yp += 32;
			}

			for ( ; i + n_elem_per_reg <= n; i += n_elem_per_reg )
			{
				const __m512d xv = _mm512_loadu_pd( xp );
				const __m512d yv = _mm512_loadu_pd( yp );
				r0 = _mm512_fmadd_pd( xv, yv, r0 );
				i0 = _mm512_fmadd_pd( xv, _mm512_permute_pd( yv, 0x55 ), i0 );

				xp += 8;
				yp += 8;
			}

			r0 = _mm512_add_pd( _mm512_add_pd( r0, r1 ), _mm512_add_pd( r2, r3 ) );
			i0 = _mm512_add_pd( _mm512_add_pd( i0, i1 ), _mm512_add_pd( i2, i3 ) );

			__m256d r256 = _mm256_add_pd( _mm512_castpd512_pd256( r0 ), _mm512_extractf64x4_pd( r0, 1 ) );
			__m256d i256 = _mm256_add_pd( _mm512_castpd512_pd256( i0 ), _mm512_extractf64x4_pd( i0, 1 ) );
			__m128d r128 = _mm_add_pd( _mm256_castpd256_pd128( r256 ), _mm256_extractf128_pd( r256, 1 ) );
			__m128d i128 = _mm_add_pd( _mm256_castpd256_pd128( i256 ), _mm256_extractf128_pd( i256, 1 ) );

			_mm256_zeroupper();

			const double sr = _mm_cvtsd_f64( r128 );
			const double si = _mm_cvtsd_f64( _mm_unpackhi_pd( r128, r128 ) );
			const double tr = _mm_cvtsd_f64( i128 );
			const double ti = _mm_cvtsd_f64( _mm_unpackhi_pd( i128, i128 ) );

			if ( bli_is_conj( conjx_use ) )
			{
				dot_re = sr + si;
				dot_im = tr - ti;
			}
			else
			{
				dot_re = sr - si;
				dot_im = tr + ti;
			}
		}
#else
		const dim_t n_elem_per_reg = 2;  /* 2 dcomplex = 4 doubles per ymm */
		const dim_t n_iter_unroll  = 4;
		const dim_t step           = n_elem_per_reg * n_iter_unroll;

		if ( n >= n_elem_per_reg )
		{
			__m256d r0 = _mm256_setzero_pd();
			__m256d r1 = _mm256_setzero_pd();
			__m256d r2 = _mm256_setzero_pd();
			__m256d r3 = _mm256_setzero_pd();
			__m256d i0 = _mm256_setzero_pd();
			__m256d i1 = _mm256_setzero_pd();
			__m256d i2 = _mm256_setzero_pd();
			__m256d i3 = _mm256_setzero_pd();

			for ( ; i + step <= n; i += step )
			{
				const __m256d x0v = _mm256_loadu_pd( xp + 0 );
				const __m256d y0v = _mm256_loadu_pd( yp + 0 );
				r0 = _mm256_fmadd_pd( x0v, y0v, r0 );
				i0 = _mm256_fmadd_pd( x0v, _mm256_permute_pd( y0v, 0x5 ), i0 );

				const __m256d x1v = _mm256_loadu_pd( xp + 4 );
				const __m256d y1v = _mm256_loadu_pd( yp + 4 );
				r1 = _mm256_fmadd_pd( x1v, y1v, r1 );
				i1 = _mm256_fmadd_pd( x1v, _mm256_permute_pd( y1v, 0x5 ), i1 );

				const __m256d x2v = _mm256_loadu_pd( xp + 8 );
				const __m256d y2v = _mm256_loadu_pd( yp + 8 );
				r2 = _mm256_fmadd_pd( x2v, y2v, r2 );
				i2 = _mm256_fmadd_pd( x2v, _mm256_permute_pd( y2v, 0x5 ), i2 );

				const __m256d x3v = _mm256_loadu_pd( xp + 12 );
				const __m256d y3v = _mm256_loadu_pd( yp + 12 );
				r3 = _mm256_fmadd_pd( x3v, y3v, r3 );
				i3 = _mm256_fmadd_pd( x3v, _mm256_permute_pd( y3v, 0x5 ), i3 );

				xp += 16;
				yp += 16;
			}

			for ( ; i + n_elem_per_reg <= n; i += n_elem_per_reg )
			{
				const __m256d xv = _mm256_loadu_pd( xp );
				const __m256d yv = _mm256_loadu_pd( yp );
				r0 = _mm256_fmadd_pd( xv, yv, r0 );
				i0 = _mm256_fmadd_pd( xv, _mm256_permute_pd( yv, 0x5 ), i0 );

				xp += 4;
				yp += 4;
			}

			r0 = _mm256_add_pd( _mm256_add_pd( r0, r1 ), _mm256_add_pd( r2, r3 ) );
			i0 = _mm256_add_pd( _mm256_add_pd( i0, i1 ), _mm256_add_pd( i2, i3 ) );

			v4df_t rv, iv;
			rv.v = r0;
			iv.v = i0;

			_mm256_zeroupper();

			const double sr = rv.d[0] + rv.d[2];
			const double si = rv.d[1] + rv.d[3];
			const double tr = iv.d[0] + iv.d[2];
			const double ti = iv.d[1] + iv.d[3];

			if ( bli_is_conj( conjx_use ) )
			{
				dot_re = sr + si;
				dot_im = tr - ti;
			}
			else
			{
				dot_re = sr - si;
				dot_im = tr + ti;
			}
		}
#endif

		if ( bli_is_conj( conjx_use ) )
		{
			for ( ; i < n; ++i )
			{
				const double xr = x[i].real;
				const double xi = x[i].imag;
				const double yr = y[i].real;
				const double yi = y[i].imag;
				dot_re += xr * yr + xi * yi;
				dot_im += xr * yi - xi * yr;
			}
		}
		else
		{
			for ( ; i < n; ++i )
			{
				const double xr = x[i].real;
				const double xi = x[i].imag;
				const double yr = y[i].real;
				const double yi = y[i].imag;
				dot_re += xr * yr - xi * yi;
				dot_im += xr * yi + xi * yr;
			}
		}
	}
	else
	{
		if ( bli_is_conj( conjx_use ) )
		{
			for ( dim_t i = 0; i < n; ++i )
			{
				const double xr = x->real;
				const double xi = x->imag;
				const double yr = y->real;
				const double yi = y->imag;
				dot_re += xr * yr + xi * yi;
				dot_im += xr * yi - xi * yr;
				x += incx;
				y += incy;
			}
		}
		else
		{
			for ( dim_t i = 0; i < n; ++i )
			{
				const double xr = x->real;
				const double xi = x->imag;
				const double yr = y->real;
				const double yi = y->imag;
				dot_re += xr * yr - xi * yi;
				dot_im += xr * yi + xi * yr;
				x += incx;
				y += incy;
			}
		}
	}

	if ( bli_is_conj( conjy ) )
		dot_im = -dot_im;

	rho->real = dot_re;
	rho->imag = dot_im;
}

