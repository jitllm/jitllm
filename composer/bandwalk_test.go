package composer

import (
	"slices"
	"testing"
)

// TestBandWalkKeepsEveryBand walks a plan whose least costly form goes A, B,
// A and then the capacity's own: every run of rows keeps its band.
func TestBandWalkKeepsEveryBand(t *testing.T) {
	a, b := band{tile: MatrixTile{Rows: 16, Cols: 128}}, band{vec: 8, out: 1}
	price := func(o band, rows int) int {
		cheap := rows <= 5 || rows > 8 && rows <= 32
		if o.vec != 0 {
			cheap = rows > 5 && rows <= 8
		}
		if cheap {
			return 1
		}
		return 3
	}
	own := func(rows int) int {
		if rows > 32 {
			return 0
		}
		return 2
	}
	upto := func(o band, n int) band {
		o.upto = n
		return o
	}
	got := walkBands([]band{a, b}, 512, own, price)
	if want := []band{upto(a, 5), upto(b, 8), upto(a, 32)}; !slices.Equal(got, want) {
		t.Fatalf("bands %+v, want %+v", got, want)
	}
}
