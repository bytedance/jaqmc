# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Citation catalog for jaqmc-contrib-lit."""

from jaqmc.utils.citations import Citation

lit = Citation(
    key="zhang_lit_2026",
    title=(
        "Electronic excitation spectra and recovery of excited states "
        "with neural network wave functions"
    ),
    bibtex=r"""
        @misc{zhang_lit_2026,
          title = {Electronic Excitation Spectra and Recovery of Excited
            States with Neural Network Wave Functions},
          author = {Zhang, Xiaoyu and Fu, Weizhong and Chen, Yixiao},
          year = 2026,
          month = sep,
          number = {arXiv:2609.36699},
          eprint = {2609.36699},
          primaryclass = {physics.chem-ph},
          publisher = {arXiv},
          doi = {10.48550/arXiv.2609.36699},
          archiveprefix = {arXiv},
        }
    """,
)
