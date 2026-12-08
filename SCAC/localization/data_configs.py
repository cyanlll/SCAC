"""Reference dataset settings; runtime parameters are specified at the pipeline call sites."""
DATASETS = {
    "cha": {"stride": 25, "max_stride_factor": 0.5},
    "act": {"stride": 50, "max_stride_factor": 1.0},
    "qvhighlight": {"stride": 50, "max_stride_factor": 0.5},
}
