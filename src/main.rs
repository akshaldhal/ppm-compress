use image::{RgbImage, open};
use ndarray::{Array2, Array3, s};
use ndarray_linalg::SVD;

const PATH: &str = "temp/grad_1024.ppm";
const K: usize = 50;

fn read_image(path: &str) -> Array3<f32> {
    let image = open(path).unwrap().into_rgb8();
    let (width, height) = image.dimensions();
    let raw = image.into_raw();
    Array3::from_shape_vec(
        (height as usize, width as usize, 3),
        raw.iter().map(|&x| x as f32 / 255.0).collect(),
    )
    .unwrap()
}

fn svd_compress(image: &Array3<f32>, k: usize) -> Array3<f32> {
    let (height, width, _) = image.dim();
    let mut result = Array3::<f32>::zeros((height, width, 3));

    for c in 0..3 {
        let channel = image.slice(s![.., .., c]).to_owned();
        let (Some(u), s, Some(vt)) = channel.svd(true, true).unwrap() else {
            panic!("SVD failed on channel {c}");
        };

        let u_k = u.slice(s![.., ..k]).to_owned();
        let s_k = Array2::from_diag(&s.slice(s![..k]));
        let vt_k = vt.slice(s![..k, ..]).to_owned();

        result
            .slice_mut(s![.., .., c])
            .assign(&u_k.dot(&s_k).dot(&vt_k));
    }

    result
}

fn save_image(image: &Array3<f32>, path: &str) {
    let (height, width, _) = image.dim();
    let raw: Vec<u8> = image
        .iter()
        .map(|&x| (x.clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    RgbImage::from_raw(width as u32, height as u32, raw)
        .unwrap()
        .save(path)
        .unwrap();
}

fn compression_ratio(width: usize, height: usize, k: usize) -> f32 {
    let original = width * height * 3;
    let compressed = k * (height + width + 1) * 3;
    original as f32 / compressed as f32
}

fn main() {
    let image = read_image(PATH);
    let (height, width, _) = image.dim();

    println!("Image: {width}x{height}");
    println!("K: {K} / {} singular values", height.min(width));
    println!(
        "Compression ratio: {:.2}x",
        compression_ratio(width, height, K)
    );

    let compressed = svd_compress(&image, K);
    let out_path = format!("output_k{K}.png");
    save_image(&compressed, &out_path);
    println!("Saved: {out_path}");
}
