# DJAI — Autonomous Music Arrangement and Mixing

DJAI is an experimental machine learning system designed to autonomously transform a playlist of existing songs into a continuous DJ mix.

The system combines variational autoencoders (VAEs), musical theory, digital signal processing (DSP), and sequential search algorithms to make context-dependent musical decisions.

Rather than generating new music, DJAI analyzes, arranges, and blends existing musical material to construct a cohesive listening experience without requiring manual transition selection or mixing instructions.

## Project Overview

Given a playlist of songs, DJAI autonomously determines:

- The order in which songs should be played.
- How long each song should play.
- Where transitions should occur.
- Where playback of incoming songs should begin.
- Which mixing techniques and parameters should be applied.
- How musical energy, pacing, and diversity should develop throughout the mix.

The project explores how learned representations of musical content can supplement traditional musical knowledge within an autonomous decision-making system.

## System Architecture

DJAI consists of five primary components:

### 1. Audio Analysis and Preprocessing

Input recordings are analyzed and divided into four-bar musical segments. Handcrafted musical features are extracted, including tempo, beat alignment, harmonic information, RMS energy, and frequency-band profiles.

### 2. Variational Autoencoder

A convolutional VAE learns 16-dimensional latent representations of musical segments from normalized log-Mel spectrograms.

These learned representations supplement handcrafted musical features in three distinct areas:

- **Transition compatibility:** Measuring learned similarity between outgoing and incoming musical passages.
- **Adaptive pacing:** Estimating musical development through changes in consecutive latent representations.
- **Historical diversity:** Evaluating incoming musical material relative to previously played content.

### 3. Autonomous Arrangement Engine

The arrangement engine formulates DJ mixing as a sequential planning and optimization problem.

Candidate actions are evaluated using a multi-objective scoring function incorporating:

- Transition compatibility.
- Mixing technique suitability.
- Strategic energy progression.
- Adaptive musical pacing.
- Historical musical diversity.

Beam search explores multiple possible arrangements, allowing the system to consider the longer-term consequences of individual musical decisions.

### 4. Mixing Technique Selection

The arranger selects from ten mixing technique families and 24 parameterized configurations, including equal-power crossfading, bass swaps, frequency-specific blending, filter sweeps, echo-assisted transitions, and loop-assisted transitions.

Technique selection considers predicted frequency-band interactions, bass continuity, contextual suitability, and technique variety.

### 5. Audio Rendering

The selected arrangement is converted into an executable playback timeline.

The rendering engine synchronizes and combines the original audio recordings using the selected mixing techniques, gain envelopes, filters, and effects to produce the final continuous mix.

## Evaluation

The system is evaluated through autonomous arrangements generated from multiple input playlists and a decision-level VAE ablation study.

The ablation study examines the functional contribution of learned musical representations by comparing arranger behavior with and without VAE-dependent information.

Experimental results demonstrate that the VAE influences candidate transition rankings, preferred playback durations, historical diversity scores, and selected arrangement actions.

These results establish a measurable contribution to musical decision-making, although further listening experiments are necessary to determine improvements in perceived musical quality.

## Technologies

- Python
- PyTorch
- Librosa
- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebooks

## Future Development

- Richer latent representations through improved VAE architectures and larger training datasets.
- Musical structure recognition, including phrase boundaries, breakdowns, buildups, and drops.
- Instrument-level source separation for more expressive mixing.
- Learned musical objectives informed by professional DJ mixes and human preferences.
- More flexible arrangement strategies, transition durations, tempo manipulation, and multi-song layering.

## Project Status

DJAI is a research-oriented proof of concept exploring the intersection of machine learning, music information retrieval, digital signal processing, and autonomous musical decision-making.
