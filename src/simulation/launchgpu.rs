use crate::simulation::interactions::{PackedInteractions, interaction_launch, upload_interactions};
use crate::simulation::kernels;
use crate::statistics::logsamples::log_samples;
use crate::statistics::magvectors::get_mag_neel;
use crate::statistics::output::handle_output;
use crate::statistics::savestate::save_state_to_file;
use crate::statistics::topological::get_topological_charge;
use crate::utils::config::config;
use crate::utils::constants::{BOHR_MAGNETON, BOLTZMANN_CONSTANT, GYROMAGNETIC_RATIO};
use crate::utils::cpuspinarray::site_to_index;
use crate::visualisation::createplot::plot;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::{CubeElement, Runtime};
use rand::RngExt;
use rand::rngs::StdRng;


fn sample_integer_positions(
    samples: Vec<[f32;3]>,
    uc_dims: [usize; 3],
) -> Vec<[usize;3]> {
    let mut positions = Vec::<[usize;3]>::new();
    for sample in samples {
        let sample_uc_x = ((sample[0] * uc_dims[0] as f32).round() as usize).clamp(0, uc_dims[0]-1);
        let sample_uc_y = ((sample[1] * uc_dims[1] as f32).round() as usize).clamp(0, uc_dims[1]-1);
        let sample_layer = ((6.0*sample[2]*uc_dims[2] as f32).round() as usize).clamp(0, 6*uc_dims[2]-1);
        positions.push([sample_uc_x, sample_uc_y, sample_layer]);
    }
    positions
}


struct KernelBuffers {
    spin_handle: Handle,
    pred_spin_handle: Handle,
    pred_deriv_handle: Handle,
    mask_handle: Handle,
    n_spins: usize,
    n_mask: usize,
}

struct KernelArgs<R: Runtime> {
    spin: ArrayArg<R>,
    pred_spin: ArrayArg<R>,
    pred_deriv: ArrayArg<R>,
    mask: ArrayArg<R>,
}

impl KernelBuffers {
    fn args<R: Runtime>(&self) -> KernelArgs<R> {
        // from_raw_parts signature varies by cubecl version; adjust as needed
        unsafe {
            KernelArgs {
                spin: ArrayArg::<R>::from_raw_parts(self.spin_handle.clone(), self.n_spins),
                pred_spin: ArrayArg::<R>::from_raw_parts(self.pred_spin_handle.clone(), self.n_spins),
                pred_deriv: ArrayArg::<R>::from_raw_parts(self.pred_deriv_handle.clone(), self.n_spins),
                mask: ArrayArg::<R>::from_raw_parts(self.mask_handle.clone(), self.n_mask),
            }
        }
    }

    fn new<R: Runtime>(
        client: &ComputeClient<R>,
        spin_array: &[f32],
        mask: &[u32],
    ) -> Self {
        let spin_handle = client.create_from_slice(f32::as_bytes(&spin_array));
        let pred_spin_handle = client.create_from_slice(f32::as_bytes(&spin_array));
        let pred_deriv_handle = client.create_from_slice(f32::as_bytes(&vec![0.0f32; spin_array.len()]));
        let mask_handle = client.create_from_slice(u32::as_bytes(&mask));

        Self {
            spin_handle,
            pred_spin_handle,
            pred_deriv_handle,
            mask_handle,
            n_spins: spin_array.len(),
            n_mask: mask.len(),
        }
    }
}

pub fn launch_gpu<R: Runtime>(
    uc_dims:[usize;3],
    interactions: PackedInteractions,
    spin_array: Vec<f32>,
    mask: Vec<u32>,
    rng: &mut StdRng,
) {


    let device = <R as Runtime>::Device::default();
    let client = R::client(&device);

    let x_cells = uc_dims[0] as u32;
    let y_cells = uc_dims[1] as u32;
    let layers = uc_dims[2] as u32 * 6u32;


    const MAX_DISPATCH_X: u32 = 65535;
    const WORKGROUP_SIZE: u32 = 256;

    let cube_dim = CubeDim::new_1d(WORKGROUP_SIZE);

    let num_spins = spin_array.len() as u32 / 3;
    let num_workgroups = num_spins.div_ceil(WORKGROUP_SIZE);

    let cube_count_x = num_workgroups.min(MAX_DISPATCH_X);
    let cube_count_y = num_workgroups.div_ceil(cube_count_x);

    let cube_count = CubeCount::Static(
        cube_count_x,
        cube_count_y,
        1,
    );

    let buffers = KernelBuffers::new::<R>(&client, &spin_array, &mask);

    let sample_uc_coords = sample_integer_positions(
        config().samples.clone(), uc_dims
    );
    let mut sample_indices:Vec<u32> = vec![];
    for sample_uc_coord in sample_uc_coords {
        sample_indices.push(site_to_index(
            sample_uc_coord[2], sample_uc_coord[0], sample_uc_coord[1], 0,
            x_cells as usize, y_cells as usize) as u32
        );
    }
    let num_samples = sample_indices.len();
    let indices_handle = client.create_from_slice(u32::as_bytes(&sample_indices));
    let sample_handle = client.empty( // batch the sample reads
          num_samples*3 * size_of::<f32>()*config().iters_per_plot as usize);

    unsafe {
        let interaction_storage = upload_interactions(
            &interactions, &client);
        let interactions_per_spin = interactions.layer_offset.len()/24;

        println!("Launching Kernel");
        let start = std::time::Instant::now();
        for iter in 1..config().iterations+1 {
            let temperature = config().initial_temperature +
                (config().final_temperature-config().initial_temperature) *
                    (iter as f32 / config().iterations as f32);
            let temperature_factor = (
                2.0*config().alpha*BOLTZMANN_CONSTANT*temperature
                    /(GYROMAGNETIC_RATIO*BOHR_MAGNETON*config().site_magnetic_moment*config().timestep)
            ).sqrt();

            let kernel_args = buffers.args::<R>();

            let gpu_interactions_data =
                interaction_launch(&interaction_storage, interactions_per_spin);

            let waveform_periods:f32 = config().osc_freq *config().timestep*iter as f32;
            let waveform_fraction = waveform_periods%1.0;

            kernels::predict_spins::launch_unchecked::<f32, R>(
                &client, cube_count.clone(), cube_dim,
                gpu_interactions_data,
                kernel_args.spin, kernel_args.pred_spin, kernel_args.pred_deriv,
                kernel_args.mask,
                layers, x_cells, y_cells,
                cube_count_x*WORKGROUP_SIZE, num_spins,
                interactions_per_spin as u32,
                config().timestep,
                config().anisotropy_strength,
                config().alpha,
                config().applied_field[0], config().applied_field[1], config().applied_field[2],
                config().site_magnetic_moment,
                config().waveform.sample(waveform_fraction),
                config().osc_sigma,
                config().osc_field[0], config().osc_field[1], config().osc_field[2],
                rng.random::<u32>(),
                temperature_factor,
                config().sot_b_dl, config().sot_b_fl, // SOT damping & field like effective B field
                config().sot_current_direction[0],
                config().sot_current_direction[1],
                config().sot_current_direction[2],
            );

            let gpu_interactions_data =
                interaction_launch(&interaction_storage, interactions_per_spin);
            let kernel_args = buffers.args::<R>();

            kernels::next_spins::launch_unchecked::<f32, R>(
                &client, cube_count.clone(), cube_dim,
                gpu_interactions_data,
                kernel_args.spin, kernel_args.pred_spin, kernel_args.pred_deriv,
                kernel_args.mask,
                layers, x_cells, y_cells,
                cube_count_x*WORKGROUP_SIZE, num_spins,
                interactions_per_spin as u32,
                config().timestep,
                config().anisotropy_strength,
                config().alpha,
                config().applied_field[0], config().applied_field[1], config().applied_field[2],
                config().site_magnetic_moment,
                config().waveform.sample(waveform_fraction),
                config().osc_sigma,
                config().osc_field[0], config().osc_field[1], config().osc_field[2],
                rng.random::<u32>(),
                temperature_factor,
                config().sot_b_dl, config().sot_b_fl, // SOT damping & field like effective B field
                config().sot_current_direction[0],
                config().sot_current_direction[1],
                config().sot_current_direction[2],
            );

            if num_samples>0 {
                kernels::sample_spins::launch_unchecked::<f32, R>(
                    &client, CubeCount::Static(1,1,1), CubeDim::new_1d(num_samples as u32),
                    ArrayArg::<R>::from_raw_parts(
                        buffers.spin_handle.clone(), spin_array.len()),
                    ArrayArg::<R>::from_raw_parts(
                        indices_handle.clone(),
                        num_samples,
                    ),
                    ArrayArg::<R>::from_raw_parts(
                        sample_handle.clone(),
                        num_samples*3
                    ),
                    ((iter-1)%config().iters_per_plot) * num_samples as u32,
                );
            }

            if iter%config().iters_per_plot==0 {
                let bytes = client.read_one(buffers.spin_handle.clone()).expect("Failed to read output");
                let output = f32::from_bytes(&bytes);
                let filename = format!("plots/{}.png", iter);
                if !config().stats_only {plot(&output, uc_dims, &*filename);}
                let (mag, neel) = get_mag_neel(&output, uc_dims, &mask);
                let charge = get_topological_charge(
                    &output, uc_dims, &mask
                );
                handle_output(iter, &start, temperature, charge, mag, neel, waveform_fraction).expect("Failed to output");

                if num_samples>0 {
                    let samples_bytes = client.read_one(sample_handle.clone())
                        .expect("Failed to read from sample handle");
                    let samples = f32::from_bytes(&samples_bytes);
                    log_samples(&*config().sample_output_file.clone(), samples,
                                config().iters_per_plot as usize, num_samples
                    ).expect("Failed to log samples");
                }
            }
        }

        // end save state
        if config().save_at_end {
            let bytes = client.read_one(buffers.spin_handle.clone()).expect("Failed to read output");
            let output = f32::from_bytes(&bytes);
            save_state_to_file(
                output,
                uc_dims,
                &*config().save_file
            ).expect("Failed to save state");
        }
    }
}
