package model

import (
	"image"
	"testing"
)

func TestEverySpanOfRowsIsRows(t *testing.T) {
	for name, sp := range map[string]Span{
		"embedding": {Embd: []float32{1}},
		"picture":   {Input: &Input{Src: &PictureInput{Img: image.NewNRGBA(image.Rect(0, 0, 1, 1))}}},
		"pair":      {Input: &Input{Src: &PairInput{}}},
		"clip":      {Input: &Input{Src: &Clip{}}},
	} {
		if !sp.Rows() {
			t.Errorf("a %s span is not rows", name)
		}
	}
	if (Span{Tokens: []int32{1}}).Rows() {
		t.Error("a token span is rows")
	}
}
