"""The oracles: the best schedule of every year with the year's weather known.

    settings.py    the settings of an oracle's plan section (getoptis_oracle, cma_oracle)
    cases.py       the cases, their yield models, the decoding onto the agents' action spaces,
                   shards of the case list
    run.py         a case's runs in rounds, the cases over worker processes, resumable
    getoptis.py    the GET-OPTIS search (ditrl.getoptis)
    cma.py         the BIPOP-CMA-ES search (pycma)
    pymoo_ga.py    the pymoo genetic algorithm of experiment E0, one restart per plan job
"""
