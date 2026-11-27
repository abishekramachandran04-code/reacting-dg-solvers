#!/usr/bin/env python3
"""Generate nonreacting 32^3-element Q3 cases; never runs the DG solver."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cantera as ct

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hpc.pravega.scaling_suite.workflow import get_case
from verification.reference_suite.common import write_case


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(gas, mach):
    gas.TPY = 350., 101325., {'O2': .233, 'N2': .767}
    speed = mach*gas.sound_speed
    length = 1600.*gas.viscosity/(gas.density*speed)
    return dict(reference_temperature_K=350., reference_pressure_Pa=101325.,
        reference_density_kg_m3=gas.density, reference_sound_speed_m_s=gas.sound_speed,
        velocity_scale_m_s=speed, length_scale_m=length, box_side_m=2*math.pi*length,
        flow_time_s=length/speed, reference_mach=mach, reference_reynolds=1600.,
        reference_cv_J_kg_K=gas.cv_mass, reference_cp_J_kg_K=gas.cp_mass,
        viscosity_reference_Pa_s=gas.viscosity, gamma_reference=gas.cp_mass/gas.cv_mass)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failure-cell', type=Path, help='Optional archived JSON to export a regression fixture')
    args = parser.parse_args()
    old_file = ROOT/'cases/tgv/air.yaml'
    original_hash = sha(old_file)
    old = ct.Solution(str(old_file))
    database = next(Path(folder)/'nasa_gas.yaml' for folder in ct.get_data_directories()
                    if (Path(folder)/'nasa_gas.yaml').is_file())
    source = {species.name:species for species in ct.Species.list_from_file(str(database))}
    species = [source[name] for name in ('O2', 'N2')]
    for item in species:
        assert item.thermo.min_temp == 200. and item.thermo.max_temp >= 6000.
        item.transport = old.species(item.name).transport
    air = ct.Solution(name='air_200K', thermo='ideal-gas', kinetics='gas', species=species,
                      reactions=[], transport_model='mixture-averaged')
    air.TPY = 350., 101325., {'O2': .233, 'N2': .767}
    air_file = ROOT/'cases/tgv/air_200K.yaml'
    serialized=air.write_yaml(header=False)
    # Keep an identical existing export: the generated timestamp alone must not
    # invalidate pinned campaign inputs when regenerating the same physics.
    if (not air_file.exists() or
            air_file.read_text().split('phases:\n',1)[-1]!=serialized.split('phases:\n',1)[-1]):
        air_file.write_text(serialized)
    loaded = ct.Solution(str(air_file))
    assert loaded.min_temp == 200. and loaded.n_reactions == 0
    max_inverse_error = 0.
    for temperature in (200., 250., 300., 350., 500., 1000., 2000., 6000.):
        for oxygen in (0., .233, 1.):
            loaded.TPY = temperature, 101325., {'O2':oxygen, 'N2':1-oxygen}
            energy, volume = loaded.int_energy_mass, 1/loaded.density
            assert min(loaded.cp_mass, loaded.cv_mass, loaded.viscosity, loaded.thermal_conductivity) > 0
            loaded.TP = 500., 101325.  # Exercise inversion from another temperature.
            loaded.UV = energy, volume
            max_inverse_error = max(max_inverse_error, abs(loaded.T-temperature))
    manifest = dict(version=1, cells_per_axis=32, degree=3, scalar_dofs_per_axis=128,
        cantera_version=ct.__version__, thermodynamics_source=dict(
            file='Cantera/data/nasa_gas.yaml', sha256=sha(database),
            url='https://github.com/Cantera/cantera/blob/main/data/nasa_gas.yaml',
            species=['O2','N2'], temperature_range_K=[loaded.min_temp, loaded.max_temp],
            transport='Copied unchanged from existing cases/tgv/air.yaml'),
        original_air_sha256=original_hash, new_air_sha256=sha(air_file),
        maximum_EOS_roundtrip_temperature_error_K=max_inverse_error, cases={})
    for name, family, gas, correction, mechanism in (
            ('low_mach_lf','low_mach',old,'aswin','cases/tgv/air.yaml'),
            ('compressible_hllc_200k_ching','compressible',air,'ching','cases/tgv/air_200K.yaml')):
        base='low_mach_lf' if family=='low_mach' else 'compressible_hllc'
        case, plan = get_case(128,3,base,20.)
        ref = reference(gas,.1 if family=='low_mach' else .5)
        case['Physics']['mechanism'] = mechanism
        case['Numerics']['correction'] = correction
        case['Mesh']['upper'] = ','.join([format(ref['box_side_m'],'.17g')]*3)
        for key,value in (('length scale',ref['length_scale_m']),('velocity scale',ref['velocity_scale_m_s']),
                          ('reference density',ref['reference_density_kg_m3'])):
            case['Taylor Green'][key] = format(value,'.17g')
        case['Time'].update(**{'final time':format(20*ref['flow_time_s'],'.17g'),
            'dt max':format(.01*ref['flow_time_s'],'.17g'),'max steps':'100000000','max retries':'14'})
        case['Output'].update(**{'every steps':'100','history every steps':'20'})
        plan.update(ref,name=name,correction=correction,mechanism=mechanism,
            mechanism_sha256=sha(ROOT/mechanism),final_time_s=20*ref['flow_time_s'],end_time_star=20.,
            thermo_temperature_range_K=[gas.min_temp,gas.max_temp],
            model_note='Original low-Mach material model' if family=='low_mach' else
                'NASA 200--6000 K O2/N2 thermodynamics; original transport; adapted Cantera M=0.5/Re=1600 benchmark')
        path=ROOT/'cases/tgv'/('nonreacting128_'+name+'.prm')
        write_case(path,case)
        plan['parameter_file']=str(path.relative_to(ROOT))
        plan['parameter_sha256']=sha(path)
        manifest['cases'][name]=dict(input=str(path.relative_to(ROOT)),input_sha256=sha(path),plan=plan)
    assert sha(old_file)==original_hash
    path=ROOT/'hpc/pravega/tgv128/campaign_manifest.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    if args.failure_cell:
        dump=json.loads(args.failure_cell.read_text())
        points=dump['support_points']
        low=[min(p[d] for p in points) for d in range(3)]
        high=[max(p[d] for p in points) for d in range(3)]
        fixture=ROOT/'verification/tgv/data/compressible_449970_cell768.txt'
        with fixture.open('w') as stream:
            stream.write('3 6 4 64 6\n')
            for point,state in zip(points,dump['before_nodes']):
                coordinates=[(point[d]-low[d])/(high[d]-low[d]) for d in range(3)]
                stream.write(' '.join(format(x,'.17g') for x in coordinates+state)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
