// Both spellings consumers use must resolve: "blis.h" (include/ in the build
// tree, include/blis/ in an install) and <blis/blis.h>.
#include "blis.h"
#include <blis/blis.h>
#ifdef BLIS_CONSUMER_CBLAS
#include <blis/cblas.h>
#endif
#include <stdio.h>

int main(void)
{
    // C = A * B for 2x2 column-major matrices.
    double a[4] = { 1.0, 3.0, 2.0, 4.0 };
    double b[4] = { 5.0, 7.0, 6.0, 8.0 };
    double c[4] = { 0.0, 0.0, 0.0, 0.0 };
    double one = 1.0, zero = 0.0;
    const double want[4] = { 19.0, 43.0, 22.0, 50.0 };

    bli_dgemm( BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, 2, 2, 2,
               &one, a, 1, 2, b, 1, 2, &zero, c, 1, 2 );
    for ( int i = 0; i < 4; ++i )
    {
        if ( c[i] != want[i] )
        {
            printf( "consumer: c[%d] = %g, want %g\n", i, c[i], want[i] );
            return 1;
        }
    }

#ifdef BLIS_CONSUMER_CBLAS
    double y = cblas_ddot( 2, a, 1, b, 1 );
    if ( y != 26.0 )
    {
        printf( "consumer: cblas_ddot = %g, want 26\n", y );
        return 1;
    }
#endif

    printf( "consumer: BLIS %s ok\n", bli_info_get_version_str() );
    return 0;
}
