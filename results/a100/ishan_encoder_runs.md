# Ishan encoder runs on NYU Bursting

The runs used the encoder code from commit `b45c28e`. Each row links to the frozen embeddings, checkpoint metadata, and validation and test scores for the completed run. Lower mean squared error is better.

| Run | Slurm job | Frames | Epochs | Validation linear | Validation kNN | Test linear | Test kNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [v5](ishan_v5_7ep/) | 83335 | 4 | 7 | 0.1185 | 0.1228 | 0.1145 | 0.1361 |
| [v6](ishan_v6_7ep/) | 83336 | 4 | 7 | 0.1133 | 0.1322 | 0.1016 | 0.1354 |
| [v7](ishan_v7_7ep/) | 83337 | 4 | 7 | 0.1627 | 0.1426 | 0.1417 | 0.1703 |
| [v8](ishan_v8_7ep/) | 83334 | 16 | 7 | 0.0390 | 0.0501 | 0.0375 | 0.0471 |
| [v6 full run](ishan_v6_30ep/) | 83496 | 4 | 30 | 0.0703 | 0.0832 | 0.0681 | 0.0719 |

The scores use `score.py` from the repository. All validation scores and the 30-epoch v6 test score were cross-checked against the NYU outputs. The four screening test scores were computed from the saved embeddings. For local scoring, the sample IDs and labels came from the validation-verified four-frame archive, restricted to valid starts for the 16-frame result.
