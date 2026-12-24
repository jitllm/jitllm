package gpu

import (
	"fmt"

	"github.com/jitllm/jitllm/composer"
)

// matrixTile is the matrix tile forced at a step of rows, or none, where the
// composer's model chooses per projection. Config.MatrixTile names the
// profile's k'th form (its own, then composer.Matrix.Tiles); WithMMATile names
// the first form of the shape it states, and a shape the profile has no form
// of is an error naming the shapes it has.
func (g *devTier) matrixTile(r *composer.Registry, dev composer.Device, rows int) (composer.MatrixTile, error) {
	f, mt, nt := g.Config.MatrixTile, g.kb.mmaMT, g.kb.mmaNT
	if f <= 0 && mt <= 0 || dev.Matrix[0] == 0 || rows < dev.Matrix[0] {
		return composer.MatrixTile{}, nil
	}
	for _, p := range r.Profile(composer.DeviceGPU).Passes {
		m, ok := p.(composer.Matrix)
		if !ok {
			continue
		}
		if f > 0 {
			if own := append([]composer.MatrixTile{m.Tile()}, m.Tiles...); f <= len(own) {
				return own[f-1], nil
			}
			continue
		}
		forms := m.Forms(dev)
		for _, t := range forms {
			if t.Rows == mt && t.Cols == nt {
				return t, nil
			}
		}
		shapes := make([]string, len(forms))
		for i, t := range forms {
			shapes[i] = fmt.Sprintf("%dx%d", t.Rows, t.Cols)
		}
		return composer.MatrixTile{}, fmt.Errorf("gpu: no matrix tile of %dx%d: the forms of %s are %v", mt, nt, g.dev.Name(), shapes)
	}
	return composer.MatrixTile{}, nil
}
