# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Core citation catalog for JaQMC and built-in methods.

See :class:`~jaqmc.utils.citations.Citation` for entry formatting conventions.
"""

from jaqmc.utils.citations import Citation

jaqmc = Citation(
    key="ren_jaqmc_2023",
    title=(
        "Towards the ground state of molecules via diffusion Monte Carlo "
        "on neural networks"
    ),
    bibtex=r"""
        @article{ren_jaqmc_2023,
          title = {Towards the Ground State of Molecules via Diffusion
            {Monte Carlo} on Neural Networks},
          author = {Ren, Weiluo and Fu, Weizhong and Wu, Xiaojie and Chen, Ji},
          year = 2023,
          month = apr,
          journal = {Nature Communications},
          volume = {14},
          number = {1},
          pages = {1860},
          publisher = {Nature Publishing Group},
          issn = {2041-1723},
          doi = {10.1038/s41467-023-37609-3},
        }
    """,
)

ferminet = Citation(
    key="pfau_ferminet_2020",
    title=(
        "Ab initio solution of the many-electron Schrodinger equation "
        "with deep neural networks"
    ),
    bibtex=r"""
        @article{pfau_ferminet_2020,
          title = {Ab Initio Solution of the Many-Electron {Schr\"odinger}
            Equation with Deep Neural Networks},
          author = {Pfau, David and Spencer, James S. and
            Matthews, Alexander G. D. G. and Foulkes, W. M. C.},
          year = 2020,
          month = sep,
          journal = {Physical Review Research},
          volume = {2},
          number = {3},
          pages = {033429},
          publisher = {American Physical Society},
          doi = {10.1103/PhysRevResearch.2.033429},
        }
    """,
)

psiformer = Citation(
    key="glehn_psiformer_2023",
    title="A self-attention ansatz for ab-initio quantum chemistry",
    bibtex=r"""
        @inproceedings{glehn_psiformer_2023,
          title = {A Self-Attention Ansatz for Ab-Initio Quantum Chemistry},
          booktitle = {The Eleventh International Conference on Learning
            Representations, {ICLR} 2023},
          author = {{von Glehn}, Ingrid and Spencer, James S. and Pfau, David},
          year = 2023,
          pages = {26380--26400},
          address = {Kigali, Rwanda},
          isbn = {978-1-7138-9925-9},
        }
    """,
)

fwdlap = Citation(
    key="li_fwdlap_2024",
    title=(
        "A computational framework for neural network-based variational "
        "Monte Carlo with Forward Laplacian"
    ),
    bibtex=r"""
        @article{li_fwdlap_2024,
          title = {A Computational Framework for Neural Network-Based
            Variational {Monte Carlo} with Forward Laplacian},
          author = {Li, Ruichen and Ye, Haotian and Jiang, Du and Wen, Xuelan
            and Wang, Chuwei and Li, Zhe and Li, Xiang and He, Di and Chen, Ji
            and Ren, Weiluo and Wang, Liwei},
          year = 2024,
          month = feb,
          journal = {Nature Machine Intelligence},
          volume = {6},
          number = {2},
          pages = {209--219},
          publisher = {Nature Publishing Group},
          issn = {2522-5839},
          doi = {10.1038/s42256-024-00794-x},
        }
    """,
)

kfac = Citation(
    key="martens_kfac_2015",
    title=("Optimizing neural networks with Kronecker-factored approximate curvature"),
    bibtex=r"""
        @inproceedings{martens_kfac_2015,
          title = {Optimizing Neural Networks with {Kronecker}-Factored
            Approximate Curvature},
          booktitle = {Proceedings of the 32nd International Conference on
            Machine Learning},
          author = {Martens, James and Grosse, Roger},
          year = 2015,
          month = jun,
          pages = {2408--2417},
          publisher = {PMLR},
          issn = {1938-7228},
        }
    """,
)

sr = Citation(
    key="sorella_sr_1998",
    title="Green function Monte Carlo with stochastic reconfiguration",
    bibtex=r"""
        @article{sorella_sr_1998,
          title = {{Green} Function {Monte Carlo} with Stochastic
            Reconfiguration},
          author = {Sorella, Sandro},
          year = 1998,
          month = may,
          journal = {Physical Review Letters},
          volume = {80},
          number = {20},
          pages = {4558--4561},
          publisher = {American Physical Society},
          issn = {0031-9007},
          doi = {10.1103/PhysRevLett.80.4558},
        }
    """,
)

min_sr = Citation(
    key="chen_min_sr_2024",
    title="Empowering deep neural quantum states through efficient optimization",
    bibtex=r"""
        @article{chen_min_sr_2024,
          title = {Empowering Deep Neural Quantum States through Efficient
            Optimization},
          author = {Chen, Ao and Heyl, Markus},
          year = 2024,
          month = jul,
          journal = {Nature Physics},
          volume = {20},
          pages = {1476--1481},
          publisher = {Nature Publishing Group},
          issn = {1745-2481},
          doi = {10.1038/s41567-024-02566-1},
        }
    """,
)

spring = Citation(
    key="goldshlager_spring_2024",
    title=(
        "A Kaczmarz-inspired approach to accelerate the optimization "
        "of neural network wavefunctions"
    ),
    bibtex=r"""
        @article{goldshlager_spring_2024,
          title = {A {Kaczmarz}-Inspired Approach to Accelerate the
            Optimization of Neural Network Wavefunctions},
          author = {Goldshlager, Gil and Abrahamsen, Nilin and Lin, Lin},
          year = 2024,
          month = nov,
          journal = {Journal of Computational Physics},
          volume = {516},
          pages = {113351},
          issn = {0021-9991},
          doi = {10.1016/j.jcp.2024.113351},
        }
    """,
)

march = Citation(
    key="gu_march_2025",
    title="Solving the Hubbard model with neural quantum states",
    bibtex=r"""
        @misc{gu_march_2025,
          title = {Solving the {Hubbard} Model with Neural Quantum States},
          author = {Gu, Yuntian and Li, Wenrui and Lin, Heng and Zhan, Bo
            and Li, Ruichen and Huang, Yifei and He, Di and Wu, Yantao and
            Xiang, Tao and Qin, Mingpu and Wang, Liwei and Lv, Dingshun},
          year = 2025,
          month = jul,
          number = {arXiv:2507.02644},
          eprint = {2507.02644},
          primaryclass = {cond-mat},
          publisher = {arXiv},
          doi = {10.48550/arXiv.2507.02644},
          archiveprefix = {arXiv},
        }
    """,
)

ecp = Citation(
    key="li_ecp_2022",
    title="Fermionic neural network with effective core potential",
    bibtex=r"""
        @article{li_ecp_2022,
          title = {Fermionic Neural Network with Effective Core Potential},
          author = {Li, Xiang and Fan, Cunwei and Ren, Weiluo and Chen, Ji},
          year = 2022,
          month = jan,
          journal = {Physical Review Research},
          volume = {4},
          number = {1},
          pages = {013021},
          publisher = {American Physical Society},
          issn = {2643-1564},
          doi = {10.1103/PhysRevResearch.4.013021},
        }
    """,
)

ph_bennett = Citation(
    key="bennett_ph_2022",
    title=(
        "High accuracy transition metal effective cores for the many-body "
        "diffusion Monte Carlo method"
    ),
    bibtex=r"""
        @article{bennett_ph_2022,
          title = {High Accuracy Transition Metal Effective Cores for the
            Many-Body Diffusion {Monte Carlo} Method},
          author = {Bennett, M. Chandler and Reboredo, Fernando A. and
            Mitas, Lubos and Krogel, Jaron T.},
          year = 2022,
          journal = {Journal of Chemical Theory and Computation},
          volume = {18},
          number = {2},
          pages = {828--839},
          publisher = {ACS Publications},
          doi = {10.1021/acs.jctc.1c00992},
        }
    """,
)

ph_ichibha = Citation(
    key="ichibha_ph_2023",
    title=(
        "Locality error free effective core potentials for 3d transition metal "
        "elements developed for the diffusion Monte Carlo method"
    ),
    bibtex=r"""
        @article{ichibha_ph_2023,
          title = {Locality Error Free Effective Core Potentials for 3d
            Transition Metal Elements Developed for the Diffusion
            {Monte Carlo} Method},
          author = {Ichibha, Tom and Nikaido, Yutaka and
            Bennett, M. Chandler and Krogel, Jaron T. and Hongo, Kenta and
            Maezono, Ryo and Reboredo, Fernando A.},
          year = 2023,
          journal = {The Journal of Chemical Physics},
          volume = {159},
          number = {16},
          pages = {164114},
          publisher = {AIP Publishing},
          doi = {10.1063/5.0175381},
        }
    """,
)

ph_fu = Citation(
    key="fu_ph_2025",
    title=(
        "Local pseudopotential unlocks the true potential of neural "
        "network-based quantum Monte Carlo"
    ),
    bibtex=r"""
        @misc{fu_ph_2025,
          title = {Local Pseudopotential Unlocks the True Potential of
            Neural Network-Based Quantum {Monte Carlo}},
          author = {Fu, Weizhong and Fujimaru, Ryunosuke and Li, Ruichen and
            Liu, Yuzhi and Wen, Xuelan and Li, Xiang and Hongo, Kenta and
            Wang, Liwei and Ichibha, Tom and Maezono, Ryo and Chen, Ji and
            Ren, Weiluo},
          year = 2025,
          month = may,
          number = {arXiv:2505.19909},
          eprint = {2505.19909},
          primaryclass = {physics},
          publisher = {arXiv},
          doi = {10.48550/arXiv.2505.19909},
          archiveprefix = {arXiv},
        }
    """,
)

spin_penalty = Citation(
    key="li_spin_penalty_2024",
    title=(
        "Spin-symmetry-enforced solution of the many-body Schrodinger "
        "equation with a deep neural network"
    ),
    bibtex=r"""
        @article{li_spin_penalty_2024,
          title = {Spin-Symmetry-Enforced Solution of the Many-Body
            {Schr\"odinger} Equation with a Deep Neural Network},
          author = {Li, Zhe and Lu, Zixiang and Li, Ruichen and Wen, Xuelan
            and Li, Xiang and Wang, Liwei and Chen, Ji and Ren, Weiluo},
          year = 2024,
          month = dec,
          journal = {Nature Computational Science},
          volume = {4},
          number = {12},
          pages = {910--919},
          publisher = {Nature Publishing Group},
          issn = {2662-8457},
          doi = {10.1038/s43588-024-00730-4},
        }
    """,
)

orbformer = Citation(
    key="foster_orbformer_2026",
    title=(
        "An ab initio foundation model of wavefunctions that accurately "
        "describes chemical bond breaking"
    ),
    bibtex=r"""
        @article{foster_orbformer_2026,
          title = {An Ab Initio Foundation Model of Wavefunctions That
            Accurately Describes Chemical Bond Breaking},
          author = {Foster, Adam and Sch{\"a}tzle, Zeno and Szab{\'o}, P. Bern{\'a}t
            and Cheng, Lixue and K{\"o}hler, Jonas and Cassella, Gino and
            Gao, Nicholas and Li, Jiawei and No{\'e}, Frank and Hermann, Jan},
          year = 2026,
          month = aug,
          journal = {Nature Communications},
          volume = {17},
          number = {1},
          pages = {9976},
          publisher = {Nature Publishing Group},
          issn = {2041-1723},
          doi = {10.1038/s41467-026-76604-2},
        }
    """,
)

deepsolid = Citation(
    key="li_deepsolid_2022",
    title="Ab initio calculation of real solids via neural network ansatz",
    bibtex=r"""
        @article{li_deepsolid_2022,
          title = {Ab Initio Calculation of Real Solids via Neural Network
            Ansatz},
          author = {Li, Xiang and Li, Zhe and Chen, Ji},
          year = 2022,
          month = dec,
          journal = {Nature Communications},
          volume = {13},
          number = {1},
          pages = {7895},
          publisher = {Nature Publishing Group},
          issn = {2041-1723},
          doi = {10.1038/s41467-022-35627-1},
        }
    """,
)

deephall = Citation(
    key="qian_deephall_2025",
    title=(
        "Describing Landau level mixing in fractional quantum Hall states "
        "with deep learning"
    ),
    bibtex=r"""
        @article{qian_deephall_2025,
          title = {Describing {Landau} Level Mixing in Fractional Quantum
            {Hall} States with Deep Learning},
          author = {Qian, Yubing and Zhao, Tongzhou and Zhang, Jianxiao and
            Xiang, Tao and Li, Xiang and Chen, Ji},
          year = 2025,
          month = apr,
          journal = {Physical Review Letters},
          volume = {134},
          number = {17},
          pages = {176503},
          publisher = {American Physical Society},
          doi = {10.1103/PhysRevLett.134.176503},
        }
    """,
)

hall_dressing = Citation(
    key="qian_hall_dressing_2026",
    title=(
        "Neural network fractional quantum Hall states with learnable "
        "orbital pair matrix factors: balancing physical priors and flexibility"
    ),
    bibtex=r"""
        @misc{qian_hall_dressing_2026,
          title = {Neural Network Fractional Quantum {Hall} States with
            Learnable Orbital Pair Matrix Factors: Balancing Physical
            Priors and Flexibility},
          author = {Qian, Yubing and Ren, Weiluo and Chen, Ji},
          year = 2026,
          month = oct,
          number = {arXiv:2610.28095},
          eprint = {2610.28095},
          primaryclass = {cond-mat.str-el},
          publisher = {arXiv},
          doi = {10.48550/arXiv.2610.28095},
          archiveprefix = {arXiv},
        }
    """,
)

moire_wigner = Citation(
    key="li_moire_wigner_2025",
    title="Emergent Wigner phases in moire superlattice from deep learning",
    bibtex=r"""
        @article{li_moire_wigner_2025,
          title = {Emergent {Wigner} Phases in Moir{\'e} Superlattice from
            Deep Learning},
          author = {Li, Xiang and Qian, Yubing and Ren, Weiluo and Xu, Yang
            and Chen, Ji},
          year = 2025,
          month = sep,
          journal = {Communications Physics},
          volume = {8},
          number = {1},
          pages = {364},
          publisher = {Nature Publishing Group},
          issn = {2399-3650},
          doi = {10.1038/s42005-025-02282-z},
        }
    """,
)

moire_ti = Citation(
    key="li_moire_ti_2025",
    title=(
        "Deep learning sheds light on integer and fractional topological insulators"
    ),
    bibtex=r"""
        @misc{li_moire_ti_2025,
          title = {Deep Learning Sheds Light on Integer and Fractional
            Topological Insulators},
          author = {Li, Xiang and Chen, Yixiao and Li, Bohao and
            Chen, Haoxiang and Wu, Fengcheng and Chen, Ji and Ren, Weiluo},
          year = 2025,
          month = mar,
          number = {arXiv:2503.11756},
          eprint = {2503.11756},
          primaryclass = {cond-mat},
          publisher = {arXiv},
          doi = {10.48550/arXiv.2503.11756},
          archiveprefix = {arXiv},
        }
    """,
)
