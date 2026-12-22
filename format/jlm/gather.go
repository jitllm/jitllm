package jlm

// The operands a row gather's index reads (an ArgIn's Index).
const (
	GatherRow      = iota // the output row: past the op's bound, the last row written
	GatherOutRows         // the result's rows
	GatherInRows          // In[0]'s rows, 0 with no input
	GatherLive            // the step's live rows
	GatherPos             // the row's position
	GatherGridW           // the request's patch grid's width
	GatherGridH           // the request's patch grid's height
	GatherMark            // the request's run of table rows before: its first plus one, 0 for none
	GatherMarkN           // that run's length
	GatherTrail           // the request's run of table rows after: its first plus one, 0 for none
	GatherTrailN          // that run's length
	GatherSamples         // the request's clip's samples
	GatherCol             // the output element's column
	GatherStep            // a diffusion step's request: its first word
	GatherStepPrev        // and its second
	GatherWindow          // and its third: the rows of one of its windows
	GatherOperands
)

// GatherNone is the source row no source holds: a gather writes zero there.
const GatherNone = 1<<32 - 1
