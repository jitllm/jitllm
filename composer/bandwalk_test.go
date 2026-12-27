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

// A form the bands take twice forms once, sized for the rows of its last
// band and past those of the band below its first.
func TestBandFormsOnce(t *testing.T) {
	bs := []band{{vec: 8, out: 1, upto: 8}, {vec: 16, out: 1, upto: 16}, {tile: MatrixTile{Rows: 64}, upto: 32},
		{vec: 16, out: 1, upto: 48}, {tile: MatrixTile{Rows: 64}, upto: 64}}
	got := formsOf(bs)
	want := []bandForm{{band{vec: 8, out: 1, upto: 8}, 0, 0}, {band{vec: 16, out: 1, upto: 48}, 8, 1},
		{band{tile: MatrixTile{Rows: 64}, upto: 64}, 16, 2}}
	if !slices.Equal(got, want) {
		t.Fatalf("forms %+v, want %+v", got, want)
	}
}
