use crate::utils::cpuspinarray::index_to_site;
use image::ImageReader;
use crate::utils::config::config;

pub fn mask_from_image(
    uc_dims: [usize; 3],
    mask_file: &str,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    // mask has to be u32 for passing to the gpu, there may be a nicer way but this works
    let mut mask:Vec<u32>=vec![];
    let full_path = ["masks/",mask_file].concat();
    let img = ImageReader::open(full_path)?.decode()?.to_luma8();

    let atoms = uc_dims[0]*uc_dims[1]*uc_dims[2]*24;
    for index in 0..atoms {
        let (layer, uc_x, uc_y, _site) =
            index_to_site(index, uc_dims[0], uc_dims[1]);

        // cut by unit cells - otherwise messes up magnetisation plot
        // masks for a-cut are oriented differently
        let fract_x = if config().a_cut {
            uc_y as f32 / uc_dims[1] as f32
        }
        else {
            uc_x as f32 / uc_dims[0] as f32
        };
        let fract_y = if config().a_cut {
            layer as f32 / (6.0*uc_dims[2] as f32)
        }
        else {
            uc_y as f32 / uc_dims[1] as f32
        };

        let (width, height) = (img.width() as f32, img.height() as f32);
        let image_x = (fract_x*width).clamp(0.0, width-1.0).round() as u32;
        let image_y = (fract_y*height).clamp(0.0, height-1.0) as u32;

        let image_pixel = img.get_pixel(image_x, image_y)[0];
        mask.push((image_pixel>=128) as u32);
    }
    Ok(mask)
}

pub fn allow_all_mask(
    uc_dims: [usize; 3],
) -> Vec<u32> {
    println!("Couldn't find mask - allowing all");
    vec![1u32; uc_dims[0]*uc_dims[1]*uc_dims[2]*24]
}
