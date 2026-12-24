package widgets

import (
	"github.com/gogpu/ui/primitives"
	"github.com/gogpu/ui/state"
	"github.com/gogpu/ui/widget"
)

// KVSignal is a label and its live value on one row.
func KVSignal(label string, value state.ReadonlySignal[string], labelColor, valueColor widget.Color, size float32) *primitives.BoxWidget {
	return primitives.HBox(
		primitives.Box(primitives.Text(label).FontSize(size).Color(labelColor)).Width(190),
		primitives.Expanded(NewParagraph("").ContentSignal(value).FontSize(size).Color(valueColor).MaxLines(1)),
	).Gap(8).PaddingXY(0, 4)
}
