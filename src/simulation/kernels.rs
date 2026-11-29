use crate::simulation::accessgpuspins::{get_array_index, pos_from_index};
use crate::simulation::field::{get_external_field, get_thermal_field};
use crate::simulation::interactions::GPUInteractions;
use crate::simulation::llg::llg_predict;
use crate::utils::vec3::*;
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub fn predict_spins<F: Float>(
    interactions_data: &GPUInteractions,
    spins: &Array<F>, pred_spins: &mut Array<F>, pred_derivs: &mut Array<F>,
    mask: &Array<u32>,
    layers: u32, x_cells: u32, y_cells: u32,
    dispatch_width: u32,
    num_spins: u32,
    num_interactions: u32,
    timestep:f32,
    anisotropy_strength:f32,
    alpha:f32,
    applied_field_x:f32, applied_field_y:f32, applied_field_z:f32,
    site_magnetic_moment:f32,
    phase_sin:f32,
    osc_sigma:f32,
    osc_field_x:f32, osc_field_y:f32, osc_field_z:f32,
    global_rng_state:u32,
    temperature_factor:f32,
    sot_b_dl:f32, sot_b_fl:f32,
    sot_sigma_x:f32, sot_sigma_y:f32, sot_sigma_z:f32,
)
{
    let i = ABSOLUTE_POS_Y * dispatch_width + ABSOLUTE_POS_X;

    if i<num_spins && mask[i as usize]==1{
        let (layer, uc_x, uc_y, site) =
            pos_from_index(i, x_cells, y_cells);
        let b_applied = Vec3::<F> {
            x: F::cast_from(applied_field_x),
            y: F::cast_from(applied_field_y),
            z: F::cast_from(applied_field_z),
        };

        let oscillation_vector = Vec3::<F> {
            x: F::cast_from(osc_field_x),
            y: F::cast_from(osc_field_y),
            z: F::cast_from(osc_field_z),
        };

        let sot_sigma = Vec3::<F> {
            x: F::cast_from(sot_sigma_x),
            y: F::cast_from(sot_sigma_y),
            z: F::cast_from(sot_sigma_z),
        };
        // if this external field is expensive, and changes slowly relative to iteration timestep
        // then could just compute in another kernel every so often
        let b_ext = get_external_field(
            uc_x, uc_y,
            x_cells, y_cells,
            F::cast_from(phase_sin),
            F::cast_from(osc_sigma),
            &oscillation_vector,
            &b_applied,
        );

        let b_therm = get_thermal_field(
            layer, uc_x, uc_y, site,
            global_rng_state,
            F::cast_from(temperature_factor),
        );

        let (pred_spin, pred_deriv) = llg_predict(
            interactions_data, spins,
            layers, x_cells, y_cells,
            timestep, anisotropy_strength, alpha,
            layer, uc_x, uc_y, site,
            num_interactions,
            site_magnetic_moment,
            &vec3_add(&b_therm, &b_ext),
            sot_b_dl, sot_b_fl, &sot_sigma
        );

        let spindex = get_array_index(layer, uc_x, uc_y, site, x_cells, y_cells);

        pred_spins[spindex] = pred_spin.x;
        pred_spins[spindex + 1] = pred_spin.y;
        pred_spins[spindex + 2] = pred_spin.z;

        pred_derivs[spindex] = pred_deriv.x;
        pred_derivs[spindex + 1] = pred_deriv.y;
        pred_derivs[spindex + 2] = pred_deriv.z;
    }
}

#[cube(launch_unchecked)]
pub fn next_spins<F: Float>(
    interactions_data: &GPUInteractions,
    spins: &mut Array<F>, pred_spins: &Array<F>, pred_derivs: &Array<F>,
    mask: &Array<u32>,
    layers: u32, x_cells: u32, y_cells: u32,
    dispatch_width: u32,
    num_spins: u32,
    num_interactions: u32,
    timestep:f32,
    anisotropy_strength:f32,
    alpha:f32,
    applied_field_x:f32, applied_field_y:f32, applied_field_z:f32,
    site_magnetic_moment:f32,
    phase_sin:f32,
    osc_sigma:f32,
    osc_field_x:f32, osc_field_y:f32, osc_field_z:f32,
    global_rng_state:u32,
    temperature_factor:f32,
    sot_b_dl:f32, sot_b_fl:f32,
    sot_sigma_x:f32, sot_sigma_y:f32, sot_sigma_z:f32,
)
{
    let i = ABSOLUTE_POS_Y * dispatch_width + ABSOLUTE_POS_X;

    if i<num_spins && mask[i as usize]==1{
        let (layer, uc_x, uc_y, site) =
            pos_from_index(i, x_cells, y_cells);
        let b_applied = Vec3::<F> {
            x: F::cast_from(applied_field_x),
            y: F::cast_from(applied_field_y),
            z: F::cast_from(applied_field_z),
        };

        let oscillation_vector = Vec3::<F> {
            x: F::cast_from(osc_field_x),
            y: F::cast_from(osc_field_y),
            z: F::cast_from(osc_field_z),
        };

        let sot_sigma = Vec3::<F> {
            x: F::cast_from(sot_sigma_x),
            y: F::cast_from(sot_sigma_y),
            z: F::cast_from(sot_sigma_z),
        };
        // if this external field is expensive, and changes slowly relative to iteration timestep
        // then could just compute in another kernel every so often
        let b_ext = get_external_field(
            uc_x, uc_y,
            x_cells, y_cells,
            F::cast_from(phase_sin),
            F::cast_from(osc_sigma),
            &oscillation_vector,
            &b_applied,
        );

        let b_therm = get_thermal_field(
            layer, uc_x, uc_y, site,
            global_rng_state,
            F::cast_from(temperature_factor),
        );

        let (_next_spin, next_deriv) = llg_predict(
            interactions_data, pred_spins, // using predicted spins for heun method
            layers, x_cells, y_cells,
            timestep, anisotropy_strength, alpha,
            layer, uc_x, uc_y, site,
            num_interactions,
            site_magnetic_moment,
            &vec3_add(&b_therm, &b_ext),
            sot_b_dl, sot_b_fl, &sot_sigma
        );

        let spindex = get_array_index(layer, uc_x, uc_y, site, x_cells, y_cells);

        let spin = Vec3::<F> {
            x: spins[spindex],
            y: spins[spindex+1],
            z: spins[spindex+2]
        };

        let pred_deriv = Vec3::<F> {
            x: pred_derivs[spindex],
            y: pred_derivs[spindex+1],
            z: pred_derivs[spindex+2]
        };

        let heun_deriv = vec3_scalar_multiply(F::cast_from(0.5_f32),
            &vec3_add(&pred_deriv, &next_deriv)
        );

        let updated_spin = vec3_norm(&vec3_add(
            &vec3_scalar_multiply(F::cast_from(timestep), &heun_deriv),
            &spin
        ));

        // rewriting into the spins buffer here is fine
        // the neighbours are read from the predicted spins, this only reads at its own index
        // no risk of reading another's index while being updated
        spins[spindex] = updated_spin.x;
        spins[spindex + 1] = updated_spin.y;
        spins[spindex + 2] = updated_spin.z;
    }
}

#[cube(launch_unchecked)]
pub fn sample_spins<F: Float>(
    spins: &Array<F>,
    indices: &Array<u32>,
    sample: &mut Array<F>,
    write_index: u32,
) {
    let i = ABSOLUTE_POS;
    let index = indices[i] as usize;
    let sample_index = write_index as usize + i;

    sample[3 * sample_index] = spins[3 * index];
    sample[3 * sample_index + 1] = spins[3 * index + 1];
    sample[3 * sample_index + 2] = spins[3 * index + 2];
}
