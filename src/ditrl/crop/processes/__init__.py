"""The daily processes of AquaCrop, compiled with numba: ports of the fork's solver functions for
the setup of this study, bit for bit. Each takes the records of a season (ditrl.crop.records) and
updates its state; they are listed in the order in which the daily step first uses them.

    development.py    growing degree days and growth stage
    roots.py          root development
    drainage.py       drainage
    runoff.py         surface runoff by the curve number method
    root_zone.py      water in the root zone, and the root zone kept between days
    irrigation.py     irrigation set by the caller
    infiltration.py   infiltration
    germination.py    germination
    water_stress.py   water stress coefficients
    canopy.py         canopy cover
    evaporation.py    soil evaporation
    transpiration.py  transpiration
    biomass.py        biomass
    harvest_index.py  reference harvest index and harvest index
"""
