# Conditional Looped-DiT for Darcy pressure prediction

**Proposed experiment.** Can a weight-shared diffusion Transformer improve a small surrogate’s steady-state pressure prediction at a useful inference cost?

## Inputs and prediction target

Each Darcy32 case pairs a permeability field with a pressure solution on a common 32 × 32 grid. Mesh coordinates and permeability are available at inference. The archive supplies one steady solution per case, so an initial pressure estimate must come from another predictor or a solver that can run on the same inputs. [Darcy32 archive](https://zenodo.org/records/12784353)

Two formulations are possible. A direct conditional model starts with Gaussian noise on the grid and generates pressure conditioned on coordinates and permeability. The proposed pilot instead uses a frozen Transolver to predict a starting field and trains a diffusion model to correct its errors.

## Residual diffusion pilot

1. Compute the starting field (p_0) from coordinates and permeability. Form training targets by subtracting this prediction from the reference pressure in the same units. Use a separate training subset for the corrector or generate out-of-fold baseline predictions so its training residuals resemble inference errors.
2. Add noise to each training residual at a sampled noise level. Give the denoiser the noisy residual, noise level, coordinates, permeability and starting field. Reuse a group of Transformer blocks within each denoiser call. The inner loop updates hidden features. The outer sampler advances the residual to the next noise level. [Looped-DiT](https://arxiv.org/abs/2609.40305)
3. At inference, start the residual sampler from Gaussian noise. Add the final correction to the frozen model’s pressure prediction. The mesh and permeability condition the model throughout sampling. The starting pressure centers the prediction, and noise supplies the diffusion prior over the correction.

## Comparisons and evaluation

Evaluate the frozen predictor alone, a deterministic residual corrector, and the looped diffusion corrector on identical held-out cases. Give both correctors the same conditioning fields and training cases. To isolate the contribution of weight sharing, include a diffusion control with independent block weights at the same number of block applications.

Select loop depth and sampler steps on validation data. Report mean per-case relative L2 pressure error, paired differences across cases and training seeds, total learned parameters, and end-to-end latency including the starting predictor and every denoiser call. Record the number of samples used per prediction and include any averaging in the latency. Reserve previously unused cases for the final comparison.
