# Tree View:
```
results/
├── flores_combined_raw.txt
├── m2m100-trimmed-2__test__20260429_110728.json
├── m2m100_418M__test__20260429_112044.json
├── m2m100_finetuned_20260426_multiun__flores_plus__20260712_165138.json
├── m2m100_finetuned_20260426_multiun__test__20260428_194225.json
├── m2m100_finetuned_20260426_multiun__test__20260515_171250.json
├── m2m100_finetuned_20260426_multiun__test__20260515_192045.json
├── m2m100_finetuned_20260427_multiun_opus__flores_plus__20260712_155336.json
├── m2m100_finetuned_20260427_multiun_opus__test__20260428_212210.json
├── m2m100_finetuned_20260427_opus__test__20260428_202734.json
├── mbart-trimmed__flores_plus__20260712_161806.json
├── mbart-trimmed__test__20260502_000833.json
├── mbart_finetuned__flores_plus__20260712_162945.json
├── mbart_finetuned__test__20260501_235728.json
├── nllb-200-distilled-600M__test__20260429_114215.json
├── nllb-600M-trimmed__flores_plus__20260712_163210.json
├── nllb-600M-trimmed__test__20260429_111157.json
├── nllb600m_finetuned__flores_plus__20260712_163714.json
├── nllb600m_finetuned__test__20260428_185619.json
├── opus-mt-en-ar__test__20260503_204854.json
├── opus-mt-en-ar__test__20260515_132456.json
├── opus-mt-en-ar__test__20260515_202628.json
└── zero_shot_20260405_184356.json

```

# Content:

## flores_combined_raw.txt

```txt
{
  "model_path": "models/m2m100_finetuned_20260426_multiun",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_165138",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 24.7949,
    "bleu_1": 48.679,
    "bleu_2": 30.1944,
    "bleu_3": 20.4707,
    "bleu_4": 13.9604,
    "brevity_penalty": 0.974,
    "chrF++": 44.6203,
    "ter": 68.1154
  },
  "confidence_intervals": null
}{
  "model_path": "models/m2m100_finetuned_20260427_multiun+opus",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_155336",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 26.0181,
    "bleu_1": 52.0517,
    "bleu_2": 32.8096,
    "bleu_3": 22.3396,
    "bleu_4": 15.3209,
    "brevity_penalty": 0.941,
    "chrF++": 46.2663,
    "ter": 65.577
  },
  "confidence_intervals": null
}{
  "model_path": "models/mbart_finetuned",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_162945",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 22.0907,
    "bleu_1": 48.6788,
    "bleu_2": 29.0031,
    "bleu_3": 18.7936,
    "bleu_4": 12.2476,
    "brevity_penalty": 0.9252,
    "chrF++": 42.8732,
    "ter": 67.9
  },
  "confidence_intervals": null
}{
  "model_path": "models/mbart-trimmed",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_161806",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 21.1894,
    "bleu_1": 49.2888,
    "bleu_2": 28.4003,
    "bleu_3": 18.0044,
    "bleu_4": 11.4758,
    "brevity_penalty": 0.9137,
    "chrF++": 42.2468,
    "ter": 67.0148
  },
  "confidence_intervals": null
}{
  "model_path": "models/nllb600m_finetuned",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_163714",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 27.8335,
    "bleu_1": 53.4601,
    "bleu_2": 34.0388,
    "bleu_3": 23.3894,
    "bleu_4": 16.2955,
    "brevity_penalty": 0.9645,
    "chrF++": 48.2517,
    "ter": 64.1111
  },
  "confidence_intervals": null
}{
  "model_path": "models/nllb-600M-trimmed",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_163210",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 29.4687,
    "bleu_1": 56.5616,
    "bleu_2": 36.6595,
    "bleu_3": 25.7482,
    "bleu_4": 18.4092,
    "brevity_penalty": 0.9359,
    "chrF++": 49.8143,
    "ter": 60.1911
  },
  "confidence_intervals": null
}
```


## m2m100-trimmed-2__test__20260429_110728.json

```json
{
  "model_path": "models/m2m100-trimmed-2",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260429_110728",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 24.9491,
    "bleu_1": 51.9178,
    "bleu_2": 32.9049,
    "bleu_3": 22.8044,
    "bleu_4": 16.1628,
    "brevity_penalty": 0.8857,
    "chrF++": 46.6356,
    "ter": 65.0924,
    "comet": 0.8371
  }
}
```


## m2m100_418M__test__20260429_112044.json

```json
{
  "model_path": "facebook/m2m100_418M",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260429_112044",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 24.8563,
    "bleu_1": 51.7848,
    "bleu_2": 32.8002,
    "bleu_3": 22.7021,
    "bleu_4": 16.0407,
    "brevity_penalty": 0.8863,
    "chrF++": 46.621,
    "ter": 65.1636,
    "comet": 0.8372
  }
}
```


## m2m100_finetuned_20260426_multiun__flores_plus__20260712_165138.json

```json
{
  "model_path": "models/m2m100_finetuned_20260426_multiun",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_165138",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 24.7949,
    "bleu_1": 48.679,
    "bleu_2": 30.1944,
    "bleu_3": 20.4707,
    "bleu_4": 13.9604,
    "brevity_penalty": 0.974,
    "chrF++": 44.6203,
    "ter": 68.1154
  },
  "confidence_intervals": null
}
```


## m2m100_finetuned_20260426_multiun__test__20260428_194225.json

```json
{
  "model_path": "models/m2m100_finetuned_20260426_multiun",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260428_194225",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 42.0411,
    "bleu_1": 64.2255,
    "bleu_2": 49.0813,
    "bleu_3": 39.6106,
    "bleu_4": 32.3825,
    "brevity_penalty": 0.9375,
    "chrF++": 58.813,
    "ter": 51.5526,
    "comet": 0.873
  }
}
```


## m2m100_finetuned_20260426_multiun__test__20260515_171250.json

```json
{
  "model_path": "models/m2m100_finetuned_20260426_multiun",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260515_171250",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 42.0411,
    "bleu_1": 64.2255,
    "bleu_2": 49.0813,
    "bleu_3": 39.6106,
    "bleu_4": 32.3825,
    "brevity_penalty": 0.9375,
    "chrF++": 58.813,
    "ter": 51.5526
  },
  "confidence_intervals": {
    "bleu": {
      "mean": 34.5871,
      "ci_low": 33.3799,
      "ci_high": 35.7298
    },
    "chrf": {
      "mean": 58.8273,
      "ci_low": 57.9355,
      "ci_high": 59.7332
    },
    "ter": {
      "mean": 55.8764,
      "ci_low": 54.611,
      "ci_high": 57.1077
    }
  }
}
```


## m2m100_finetuned_20260426_multiun__test__20260515_192045.json

```json
{
  "model_path": "models/m2m100_finetuned_20260426_multiun",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260515_192045",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 42.0411,
    "bleu_1": 64.2255,
    "bleu_2": 49.0813,
    "bleu_3": 39.6106,
    "bleu_4": 32.3825,
    "brevity_penalty": 0.9375,
    "chrF++": 58.813,
    "ter": 51.5526
  },
  "confidence_intervals": null
}
```


## m2m100_finetuned_20260427_multiun_opus__flores_plus__20260712_155336.json

```json
{
  "model_path": "models/m2m100_finetuned_20260427_multiun+opus",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_155336",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 26.0181,
    "bleu_1": 52.0517,
    "bleu_2": 32.8096,
    "bleu_3": 22.3396,
    "bleu_4": 15.3209,
    "brevity_penalty": 0.941,
    "chrF++": 46.2663,
    "ter": 65.577
  },
  "confidence_intervals": null
}
```


## m2m100_finetuned_20260427_multiun_opus__test__20260428_212210.json

```json
{
  "model_path": "models/m2m100_finetuned_20260427_multiun+opus",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260428_212210",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 39.5541,
    "bleu_1": 62.8588,
    "bleu_2": 47.029,
    "bleu_3": 37.2346,
    "bleu_4": 29.9435,
    "brevity_penalty": 0.9283,
    "chrF++": 57.2278,
    "ter": 53.2708,
    "comet": 0.868
  }
}
```


## m2m100_finetuned_20260427_opus__test__20260428_202734.json

```json
{
  "model_path": "models/m2m100_finetuned_20260427_opus",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260428_202734",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 36.9772,
    "bleu_1": 60.945,
    "bleu_2": 44.5759,
    "bleu_3": 34.6926,
    "bleu_4": 27.4507,
    "brevity_penalty": 0.922,
    "chrF++": 55.341,
    "ter": 55.2517,
    "comet": 0.8609
  }
}
```


## mbart-trimmed__flores_plus__20260712_161806.json

```json
{
  "model_path": "models/mbart-trimmed",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_161806",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 21.1894,
    "bleu_1": 49.2888,
    "bleu_2": 28.4003,
    "bleu_3": 18.0044,
    "bleu_4": 11.4758,
    "brevity_penalty": 0.9137,
    "chrF++": 42.2468,
    "ter": 67.0148
  },
  "confidence_intervals": null
}
```


## mbart-trimmed__test__20260502_000833.json

```json
{
  "model_path": "models/mbart-trimmed",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260502_000833",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 13.6524,
    "bleu_1": 35.9669,
    "bleu_2": 18.6864,
    "bleu_3": 11.3042,
    "bleu_4": 7.1055,
    "brevity_penalty": 0.8957,
    "chrF++": 31.7018,
    "ter": 80.7678,
    "comet": 0.7477
  }
}
```


## mbart_finetuned__flores_plus__20260712_162945.json

```json
{
  "model_path": "models/mbart_finetuned",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_162945",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 22.0907,
    "bleu_1": 48.6788,
    "bleu_2": 29.0031,
    "bleu_3": 18.7936,
    "bleu_4": 12.2476,
    "brevity_penalty": 0.9252,
    "chrF++": 42.8732,
    "ter": 67.9
  },
  "confidence_intervals": null
}
```


## mbart_finetuned__test__20260501_235728.json

```json
{
  "model_path": "models/mbart_finetuned",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260501_235728",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 39.8393,
    "bleu_1": 63.576,
    "bleu_2": 47.6861,
    "bleu_3": 37.906,
    "bleu_4": 30.6412,
    "brevity_penalty": 0.9197,
    "chrF++": 57.4693,
    "ter": 52.8756,
    "comet": 0.8742
  }
}
```


## nllb-200-distilled-600M__test__20260429_114215.json

```json
{
  "model_path": "facebook/nllb-200-distilled-600M",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260429_114215",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 26.8247,
    "bleu_1": 55.1068,
    "bleu_2": 35.9222,
    "bleu_3": 25.4814,
    "bleu_4": 18.424,
    "brevity_penalty": 0.864,
    "chrF++": 48.4414,
    "ter": 62.9053,
    "comet": 0.8452
  }
}
```


## nllb-600M-trimmed__flores_plus__20260712_163210.json

```json
{
  "model_path": "models/nllb-600M-trimmed",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_163210",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 29.4687,
    "bleu_1": 56.5616,
    "bleu_2": 36.6595,
    "bleu_3": 25.7482,
    "bleu_4": 18.4092,
    "brevity_penalty": 0.9359,
    "chrF++": 49.8143,
    "ter": 60.1911
  },
  "confidence_intervals": null
}
```


## nllb-600M-trimmed__test__20260429_111157.json

```json
{
  "model_path": "models/nllb-600M-trimmed",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260429_111157",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 26.4345,
    "bleu_1": 54.0462,
    "bleu_2": 34.8138,
    "bleu_3": 24.4822,
    "bleu_4": 17.6136,
    "brevity_penalty": 0.8808,
    "chrF++": 48.0683,
    "ter": 64.0296,
    "comet": 0.8418
  }
}
```


## nllb600m_finetuned__flores_plus__20260712_163714.json

```json
{
  "model_path": "models/nllb600m_finetuned",
  "dataset": "openlanguagedata/flores_plus",
  "n_samples": 1012,
  "timestamp": "20260712_163714",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 27.8335,
    "bleu_1": 53.4601,
    "bleu_2": 34.0388,
    "bleu_3": 23.3894,
    "bleu_4": 16.2955,
    "brevity_penalty": 0.9645,
    "chrF++": 48.2517,
    "ter": 64.1111
  },
  "confidence_intervals": null
}
```


## nllb600m_finetuned__test__20260428_185619.json

```json
{
  "model_path": "models/nllb600m_finetuned",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260428_185619",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 37.6979,
    "bleu_1": 61.833,
    "bleu_2": 45.3317,
    "bleu_3": 35.4012,
    "bleu_4": 28.1066,
    "brevity_penalty": 0.9225,
    "chrF++": 55.7884,
    "ter": 55.0357,
    "comet": 0.864
  }
}
```


## opus-mt-en-ar__test__20260503_204854.json

```json
{
  "model_path": "Helsinki-NLP/opus-mt-en-ar",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260503_204854",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 44.5931,
    "bleu_1": 60.9963,
    "bleu_2": 48.21,
    "bleu_3": 40.0212,
    "bleu_4": 33.6002,
    "brevity_penalty": 1.0,
    "chrF++": 58.7714,
    "ter": 58.59,
    "comet": 0.7911
  }
}
```


## opus-mt-en-ar__test__20260515_132456.json

```json
{
  "model_path": "Helsinki-NLP/opus-mt-en-ar",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260515_132456",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 44.5931,
    "bleu_1": 60.9963,
    "bleu_2": 48.21,
    "bleu_3": 40.0212,
    "bleu_4": 33.6002,
    "brevity_penalty": 1.0,
    "chrF++": 58.7714,
    "ter": 58.59
  },
  "confidence_intervals": {
    "bleu": {
      "mean": 35.7336,
      "ci_low": 34.3122,
      "ci_high": 37.0902
    },
    "chrf": {
      "mean": 58.7432,
      "ci_low": 57.7082,
      "ci_high": 59.6736
    },
    "ter": {
      "mean": 58.917,
      "ci_low": 57.3771,
      "ci_high": 60.3401
    }
  }
}
```


## opus-mt-en-ar__test__20260515_202628.json

```json
{
  "model_path": "Helsinki-NLP/opus-mt-en-ar",
  "dataset": "data/prepared/multiun/test",
  "n_samples": 1500,
  "timestamp": "20260515_202628",
  "hostname": "drdhn-X11DPG-OT",
  "device": "cuda",
  "scores": {
    "bleu": 44.5931,
    "bleu_1": 60.9963,
    "bleu_2": 48.21,
    "bleu_3": 40.0212,
    "bleu_4": 33.6002,
    "brevity_penalty": 1.0,
    "chrF++": 58.7714,
    "ter": 58.59
  },
  "confidence_intervals": {
    "bleu": {
      "mean": 44.5240,
      "ci_low": 43.0837,
      "ci_high": 45.8659
    },
    "chrf": {
      "mean": 58.7877,
      "ci_low": 57.6416,
      "ci_high": 59.9076
    },
    "ter": {
      "mean": 58.8465,
      "ci_low": 57.3132,
      "ci_high": 60.5050
    }
  }
}
```


## zero_shot_20260405_184356.json

```json
{
  "facebook/m2m100_418M": {
    "opus-100": {
      "bleu": 12.8767,
      "ter": 86.3488,
      "bert_score_p": 0.7963,
      "bert_score_r": 0.7876,
      "bert_score_f1": 0.7916,
      "length_ratio": 1.0193
    },
    "multiun": {
      "bleu": 16.2996,
      "ter": 76.8201,
      "bert_score_p": 0.8281,
      "bert_score_r": 0.8135,
      "bert_score_f1": 0.8204,
      "length_ratio": 0.8942
    }
  },
  "facebook/mbart-large-50-many-to-many-mmt": {
    "opus-100": {
      "bleu": 9.2576,
      "ter": 87.5439,
      "bert_score_p": 0.8008,
      "bert_score_r": 0.7922,
      "bert_score_f1": 0.7962,
      "length_ratio": 0.9915
    },
    "multiun": {
      "bleu": 9.0414,
      "ter": 89.136,
      "bert_score_p": 0.7942,
      "bert_score_r": 0.7802,
      "bert_score_f1": 0.7868,
      "length_ratio": 0.9318
    }
  },
  "facebook/nllb-200-distilled-600M": {
    "opus-100": {
      "bleu": 15.7074,
      "ter": 77.1268,
      "bert_score_p": 0.8216,
      "bert_score_r": 0.8113,
      "bert_score_f1": 0.816,
      "length_ratio": 0.9605
    },
    "multiun": {
      "bleu": 18.5455,
      "ter": 74.2145,
      "bert_score_p": 0.8386,
      "bert_score_r": 0.8216,
      "bert_score_f1": 0.8296,
      "length_ratio": 0.899
    }
  },
  "Helsinki-NLP/opus-mt-en-ar": {
    "opus-100": {
      "bleu": 26.2549,
      "ter": 69.9157,
      "bert_score_p": 0.824,
      "bert_score_r": 0.8173,
      "bert_score_f1": 0.8202,
      "length_ratio": 0.9808
    },
    "multiun": {
      "bleu": 34.728,
      "ter": 60.5181,
      "bert_score_p": 0.8634,
      "bert_score_r": 0.8562,
      "bert_score_f1": 0.8594,
      "length_ratio": 0.9327
    }
  }
}
```

