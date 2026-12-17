#!/usr/bin/env python3
"""Record each stated class's OWN config defaults, for the gate that holds the
library's defaults to them.

    $JITLLM_HF_PY scripts/genclassdefaults.py convert/testdata/classdefaults.json <class> [class ...]

The path comes first because transformers logs to STDOUT: a redirect puts its
warnings in front of the JSON, and the gate reads "invalid character 'I'".

AGENTS.md RULE 7: "An absent key takes the CLASS's default (the `??` default its
library file states), never the tree's." Nothing checked that. A library file's
`?? <literal>` is a claim about a transformers dataclass, and four statements
shipped reading the REFERENCE CONVERTER's derivation where the class states a
constant -- `num_key_value_heads ?? num_attention_heads` where Gemma 2 states a
flat 4, `head_dim ?? hidden_size/num_attention_heads` where GLM-4 states a flat
128, `query_pre_attn_scalar ?? head_dim` where Gemma 2 and Gemma 3 state 256.
Every one of them passed `TestDenseHFClassDefaults`, whose shared base config
makes the derived value and the flat one the same number.

What this writes is the only authority on the question: `cls.config_class()`
with no arguments, as a dict. The gate (convert.TestStatedDefaultsAreTheClasss)
drops one key at a time from it and demands the container not move -- which is
the same question without parsing a single expression.

The volatile keys are stripped: a transformers version, a dtype and the label
maps say nothing about a graph and would churn the file on every upgrade.
"""
import json
import sys

import transformers

SKIP = {"transformers_version", "id2label", "label2id", "architectures", "dtype", "torch_dtype"}


def finite(v):
    """JSON Go can read. Python writes float('inf') as the bare word Infinity,
    which Go's decoder refuses -- Granite's time_step_limit is [0.0, inf] --
    so an infinity is written as the string the gate compares as a string."""
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return str(v)
    if isinstance(v, list):
        return [finite(x) for x in v]
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    return v


def defaults(name):
    """The class's own config defaults, or None where there is no reachable
    config class to ask (a class transformers defines without one, or whose
    constructor needs arguments)."""
    cls = getattr(transformers, name, None)
    if cls is None:
        return None
    cfg = getattr(cls, "config_class", None)
    if cfg is None:
        return None
    try:
        d = cfg().to_dict()
    except Exception:
        return None
    return {k: finite(v) for k, v in d.items() if not k.startswith("_") and k not in SKIP}


def main(path, names):
    out, missing = {}, []
    for n in sorted(set(names)):
        d = defaults(n)
        if d is None:
            missing.append(n)
            continue
        out[n] = d
    with open(path, "w") as f:
        json.dump({"version": transformers.__version__, "classes": out, "no_config_class": missing},
                  f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    print("wrote", path, len(out), "classes,", len(missing), "without a config class", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: genclassdefaults.py <out.json> <class> [class ...]")
    main(sys.argv[1], sys.argv[2:])
