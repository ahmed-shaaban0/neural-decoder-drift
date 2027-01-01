# Papers behind this work

What was read, what it claims, and what came out when it was tried here. Full references are in [references.bib](references.bib). The papers themselves are linked, not copied.

## Notes

For every paper that was read: its claim in our own words, what is used or tested here, what came out, and in which file. The newest note comes first.

*No notes yet.*

## To read, and why

- [Few-shot Algorithms for Consistent Neural Decoding (FALCON) Benchmark](https://doi.org/10.1101/2024.09.15.613126) (`karpowicz2024falcon`). The benchmark: tasks, splits and simple decoders. Our splits have to be explained against it (H11).
- [Generalizable, real-time neural decoding with hybrid state-space models](https://arxiv.org/abs/2506.05320) (`ryoo2025`). Fast recurrent models on spike tokens, trained on many recordings (H13, H16).
- [Neural Data Transformer 2: Multi-context Pretraining for Neural Spiking Activity](https://doi.org/10.1101/2023.09.18.558113) (`ye2023`). Training on several recordings, animals and tasks: which of them helps (H13)?
- [A Generalist Intracortical Motor Decoder](https://doi.org/10.1101/2025.02.02.634313) (`ye2025`). The same at a much larger size, with an honest list of what did not get better (H13).
- [Inferring single-trial neural population dynamics using sequential auto-encoders](https://doi.org/10.1038/s41592-018-0109-9) (`pandarinath2018`). Latent dynamics behind spikes, the base of several alignment methods.
- [Learnable latent embeddings for joint behavioural and neural analysis](https://doi.org/10.1038/s41586-023-06031-6) (`schneider2023`). Embeddings that agree between days and animals, another way to align (H12).
- [Stable task information from an unstable neural population](https://doi.org/10.7554/eLife.51121) (`rule2020`). How the brain itself could read out a code that drifts slowly.
- [Long-term stability of neural prosthetic control signals from silicon cortical arrays in rhesus macaque motor cortex](https://doi.org/10.1088/1741-2560/8/4/045005) (`chestek2011`). How stable are signals over months in the same task (H14)?
- [Intracortical recording stability in human brain–computer interface users](https://doi.org/10.1088/1741-2552/aab7a0) (`downey2018`). The same question for people with implants (H14).
- [Stabilizing brain-computer interfaces through alignment of latent dynamics](https://doi.org/10.1038/s41467-025-59652-y) (`karpowicz2025`). Alignment through latent dynamics without labels, the strongest published relative of rescaling (H12).
- [Generalized Shape Metrics on Neural Representations](https://arxiv.org/abs/2110.14739) (`williams2021`). Distances between the activity of two days that ignore rotation, useful for the alarm.
