# Citing JaQMC

If you use JaQMC in your research, please cite the following paper, which introduced the first version of the software.

> W. Ren, W. Fu, X. Wu, and J. Chen, Towards the ground state of molecules via diffusion Monte Carlo on neural networks, Nat Commun 14, 1860 (2023).

````{dropdown} BibTeX entry
```{bibtex} ren_jaqmc_2023
```
````

## Automatic citation export

Every JaQMC workflow inspects its resolved configuration at startup (including under `--dry-run`) and logs the citations that apply to that run, along with the configuration paths that introduced each entry and a ready-to-run export command:

```text
Citations for this configuration:
  ren_jaqmc_2023      (workflow)
  pfau_ferminet_2020  (wf)
  li_fwdlap_2024      (estimators.energy.kinetic)
  martens_kfac_2015   (train.optim)
Export BibTeX: jaqmc cite ren_jaqmc_2023 pfau_ferminet_2020 li_fwdlap_2024 martens_kfac_2015
```

Use `jaqmc cite` to export BibTeX entries directly from the command line:

```bash
# Export specific entries from a workflow summary
jaqmc cite ren_jaqmc_2023 pfau_ferminet_2020 li_fwdlap_2024

# List all available citation keys and titles
jaqmc cite --list

# Export the complete citation catalog
jaqmc cite --all
```

Contributed packages installed in the environment can register additional citations via the `jaqmc.citations` entry-point group, which are picked up automatically by both workflow logs and `jaqmc cite`.

## Method and component citations

If you prefer to copy BibTeX entries manually instead of using `jaqmc cite`, the dropdowns below list the papers for each built-in technique.

````{dropdown} FermiNet architecture (enabled by default)
```{bibtex} pfau_ferminet_2020
```
````

````{dropdown} Psiformer architecture
```{bibtex} glehn_psiformer_2023
```
````

````{dropdown} Forward Laplacian (enabled by default)
```{bibtex} li_fwdlap_2024
```
````

````{dropdown} KFAC optimizer (enabled by default)
```{bibtex} martens_kfac_2015
```
````

````{dropdown} Stochastic reconfiguration (SR)
```{bibtex} sorella_sr_1998 chen_min_sr_2024
```
`spring_mu` is enabled by default (`0.9`). Unless you disable it (`spring_mu=null`), also cite:
```{bibtex} goldshlager_spring_2024
```
`march_beta` is enabled by default (`0.995`). Unless you disable it (`march_beta=null`), also cite:
```{bibtex} gu_march_2025
```
````

````{dropdown} Semi-local pseudopotential (ECP)
```{bibtex} li_ecp_2022
```
````

````{dropdown} Pseudo Hamiltonian
The PH theory and reference data come from Bennett et al. (2022) and Ichibha et al. (2023). The NNQMC + Forward Laplacian integration follows Fu et al. (2025).
```{bibtex} bennett_ph_2022 ichibha_ph_2023 fu_ph_2025
```
````

````{dropdown} Determinant balancing (enabled by default in training workflows)
```{bibtex} foster_orbformer_2026
```
````

````{dropdown} Spin penalty
```{bibtex} li_spin_penalty_2024
```
````

````{dropdown} Solids and electron gas
```{bibtex} li_deepsolid_2022
```
````

````{dropdown} Fractional quantum Hall
```{bibtex} qian_deephall_2025
```
If you enabled learnable flux dressing (`wf.dressing.degree > 0` with `wf.dressing.type=full`), also cite:
```{bibtex} qian_hall_dressing_2026
```
````

````{dropdown} Moire superlattices
```{bibtex} li_moire_wigner_2025 li_moire_ti_2025
```
````
