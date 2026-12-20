package jlm

import (
	"path/filepath"
	"strings"
	"testing"
)

// predictSource is migrateSource's one-block model with a prediction block
// after it: block 1 stores the projection, and the statement states stated
// blocks.
func predictSource(stated int) *Source {
	src := smallSource()
	k := uint64(src.Config.NEmbd)
	e := Tensor{Role: RolePredictProj, Block: 1, Index: -1, Type: TypeF32, NDim: 2, Data: make([]byte, 4*2*k*k),
		Name: RolePredictProj.String()}
	e.Dims[0], e.Dims[1] = 2*k, k
	src.Tensors = append(src.Tensors, e)
	src.Config.Blocks = BlockGraphs{Graphs: []string{"a"}, Of: make([]uint16, stated)}
	return src
}

// TestPredictionBlocksAreTheStatedBlocks: the record keeps no count of
// prediction blocks; they are the blocks the statement states past the
// trunk. A container storing a prediction block its statement leaves out
// does not open, because nothing would run that block.
func TestPredictionBlocksAreTheStatedBlocks(t *testing.T) {
	fp := Fingerprint{Host: "test"}
	dir := t.TempDir()
	fresh := filepath.Join(dir, "fresh"+Ext)
	if _, err := Write(fresh, predictSource(2), fp); err != nil {
		t.Fatal(err)
	}
	f, err := Open(fresh)
	if err != nil {
		t.Fatal(err)
	}
	if n := f.Config().PredictionBlocks(); n != 1 {
		t.Fatalf("%d prediction blocks, want the one the statement states past the trunk", n)
	}
	f.Close()

	left := filepath.Join(dir, "left"+Ext)
	if _, err := Write(left, predictSource(1), fp); err != nil {
		t.Fatal(err)
	}
	if f, err := Open(left); err == nil {
		f.Close()
		t.Fatal("a container storing a prediction block its statement leaves out opened")
	} else if !strings.Contains(err.Error(), "past the 1 blocks its graphs state") {
		t.Fatalf("the refusal %q does not name the statement", err)
	} else {
		t.Logf("a prediction block left out: %v", err)
	}
}
