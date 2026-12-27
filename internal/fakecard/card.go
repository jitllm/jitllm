// Package fakecard is a card that serves nothing, for the gates' fake
// devices: each embeds Card and answers what it fakes. Only tests import it.
package fakecard

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
)

// Card answers every call of a card, its runner and its view as one that holds
// and serves nothing: false, zero and nil. The fake embedding it states
// Attach and ForModel, itself.
type Card struct{}

func (Card) AccountOn(string) (device.Account, bool)                                    { return device.Account{}, false }
func (Card) ChunkRows() int                                                             { return 0 }
func (Card) CloseModel(uint64, device.Homer)                                            {}
func (Card) CopyFrom(int, int, int, int) (int, bool)                                    { return 0, false }
func (Card) CopyRows(int, int, int, int, int, int, []float32, []float32) bool           { return false }
func (Card) DeclineSize(int, uint64, uint64) string                                     { return "" }
func (Card) DeviceOf(int) (string, bool)                                                { return "", false }
func (Card) EmbedRows([]int32, int, []float32) bool                                     { return false }
func (Card) Err() string                                                                { return "" }
func (Card) ErrCause() device.FailCause                                                 { return device.FailCause(0) }
func (Card) ExpectKV(int)                                                               {}
func (Card) ForModel(uint64) device.Card                                                { return nil }
func (Card) ForgetModel(uint64, device.Homer)                                           {}
func (Card) FormOptional()                                                              {}
func (Card) FramesOf(string, *jlm.File) *jlm.Frames                                     { return nil }
func (Card) HasRec(int, string) bool                                                    { return false }
func (Card) HeadDeviceName() (string, bool)                                             { return "", false }
func (Card) HistoryAway() int                                                           { return 0 }
func (Card) HistoryBack() bool                                                          { return false }
func (Card) HoldModel(uint64)                                                           {}
func (Card) HoldsBlock(int) bool                                                        { return false }
func (Card) HoldsExperts(int) bool                                                      { return false }
func (Card) HostReserved() uint64                                                       { return 0 }
func (Card) KVRoom() (int, int)                                                         { return 0, 0 }
func (Card) Layers(int, int, int, int, []float32, device.RopeTables, *device.Head) bool { return false }
func (Card) LayersPhase(int, int, int, int, int, int, []float32, device.RopeTables) bool {
	return false
}
func (Card) LayersRows(int, int, []int, []int, int, []float32, device.RopeTables, *device.Head) bool {
	return false
}
func (Card) LayersSessions(int, int, []device.Runner, []int, []float32, device.RopeTables, *device.Head) bool {
	return false
}
func (Card) LoadRec(int, string) bool                                      { return false }
func (Card) MapKV(int, int, string, int) bool                              { return false }
func (Card) MigrateHistory(int, int, []float32, int, bool) bool            { return false }
func (Card) MigrateKV(int, []float32, []float32, int, bool) bool           { return false }
func (Card) MigrateKVRange(int, int, int, []float32, []float32, bool) bool { return false }
func (Card) MigrateRec(int, []float32, []float32, bool) bool               { return false }
func (Card) MoveBlock(int, string, *device.LayerPlan, *device.LayerWeights, int) (device.BlockMoved, error) {
	return device.BlockMoved{}, nil
}
func (Card) Pin(int, bool) bool                                          { return false }
func (Card) PipelineDepth() int                                          { return 0 }
func (Card) PlanBlocks(int, uint64, uint64) bool                         { return true }
func (Card) PlanPages([]uint64) bool                                     { return true }
func (Card) PrepHead(*device.Head) bool                                  { return false }
func (Card) PrepHeadOn(string, *device.Head) (bool, error)               { return false, nil }
func (Card) PrepLayer(int, *device.LayerPlan, *device.LayerWeights) bool { return false }
func (Card) PrepLayerOn(string, int, *device.LayerPlan, *device.LayerWeights) (bool, error) {
	return false, nil
}
func (Card) PrepRows(*device.RowsPart) bool                                 { return false }
func (Card) PrewarmKV(int)                                                  {}
func (Card) PrewarmLayer(int, *device.LayerPlan, *device.LayerWeights) bool { return false }
func (Card) PublishKV(int, int, string) bool                                { return false }
func (Card) PublishKVs([]int32, []int32, []string) bool                     { return false }
func (Card) ReadRows(int, int, int, int, int, []float32, []float32) bool    { return false }
func (Card) RecKeepPrep(int) error                                          { return nil }
func (Card) RecKeepRows(int)                                                {}
func (Card) RecMark()                                                       {}
func (Card) RecRestoreRow(int) bool                                         { return false }
func (Card) RecRewind() bool                                                { return false }
func (Card) RecSteps() int                                                  { return 0 }
func (Card) Refused() []int                                                 { return nil }
func (Card) ReleaseForms(int, int)                                          {}
func (Card) ReleaseHead()                                                   {}
func (Card) ReleaseLayers(int, int)                                         {}
func (Card) ReleaseLayersHome(int, int, device.Homer)                       {}
func (Card) ReleaseModel(uint64)                                            {}
func (Card) ReleaseRows(*device.RowsPart)                                   {}
func (Card) ReleasesHostPage(int) bool                                      { return false }
func (Card) Reserve(int, int) bool                                          { return false }
func (Card) ReserveKV(int) bool                                             { return false }
func (Card) ReserveKVKept(int) bool                                         { return false }
func (Card) ReserveRows(int, int) bool                                      { return false }
func (Card) ResetRecRows([]int) bool                                        { return false }
func (Card) RetireMoved()                                                   {}
func (Card) RoomAsked(int) (uint64, bool)                                   { return 0, false }
func (Card) RoomGen() uint64                                                { return 0 }
func (Card) RowsChunk() int                                                 { return 0 }
func (Card) RowsRoom(int, int, *device.Head) (bool, error)                  { return false, nil }
func (Card) RowsWidth(int) int                                              { return 0 }
func (Card) RunRows(*device.RowsPart, int, []uint32, []uint32, []uint32, []float32, ...[]float32) bool {
	return false
}
func (Card) SetActWindow(int)                                                          {}
func (Card) SetCut([]float32)                                                          {}
func (Card) SetFrameBudget(*jlm.File, uint64)                                          {}
func (Card) SetGridCells([]uint32, int) bool                                           { return false }
func (Card) SetKeyRuns([]device.KeyRun, []device.KeyRun)                               {}
func (Card) SetLayerInputs([]float32)                                                  {}
func (Card) SetRequest([]uint32)                                                       {}
func (Card) SetRowWindows([]device.KeyRun)                                             {}
func (Card) SetTokens([]int32)                                                         {}
func (Card) SettleSqueeze()                                                            {}
func (Card) SharePage(int) int                                                         { return 0 }
func (Card) SizeSpaces()                                                               {}
func (Card) SnapRec(int, int, string) bool                                             { return false }
func (Card) SnapRecs([]int32, int, string) bool                                        { return false }
func (Card) SpillAfter(int) bool                                                       { return false }
func (Card) Squeezed() bool                                                            { return false }
func (Card) StageBlock(int, string, *device.LayerPlan, *device.LayerWeights, int) bool { return false }
func (Card) StageHead(string, *device.Head) bool                                       { return false }
func (Card) Stream(int, bool) bool                                                     { return false }
func (Card) StreamOn(string, int, bool) error                                          { return nil }
func (Card) TakenStaged() int                                                          { return 0 }
func (Card) TrimKV(int) bool                                                           { return false }
func (Card) Unstage(int, int)                                                          {}
func (Card) UploadKV(int, int, string, []float32, []float32, int) bool                 { return false }

func (Card) BeginPlacement()                        {}
func (Card) EndPlacement()                          {}
func (Card) PlannedRuns(int, int) [][2]int          { return nil }
func (Card) BeginRuns(uint64) bool                  { return false }
func (Card) EndRuns()                               {}
func (Card) ComposeCode([]int, []*device.LayerPlan) {}
func (Card) WarmCode([]int, []*device.LayerPlan)    {}
func (Card) SetForm(int)                            {}
func (Card) SetSplit(*device.SplitOut)              {}
func (Card) SetPrompt(bool)                         {}
func (Card) SetSeqMarks(int, []uint32) error        { return nil }
func (Card) Detach()                                {}
func (Card) HeldBytes() uint64                      { return 0 }
