use crate::banded::{BandedLdl, BandedSym};
use crate::cross_validation::every_fifth_element;
use crate::errors::WhittakerError;
use crate::{CrossValidationResult, OptimisedSmoothResult, WHITTAKER_X_EPSILON};
use nalgebra::DMatrix;

#[cfg(feature = "rayon")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// Whitaker-Eilers Smoother and Interpolator
///
/// The smoother must be created via [WhittakerSmoother::new()] and once created, can be reused to smooth multiple sets of data as
/// efficiently as possible. You can update `lambda`, the smoothness; the order of the smoother `order`; the measurement `weights`; or the sample
/// times/positions `x_input` through the provided functions. They enable you to control the smoother without remaking costly matrices.
///
pub struct WhittakerSmoother {
    lambda: f64,
    order: usize,
    data_length: usize,
    x_input: Option<Vec<f64>>,
    weights: Option<Vec<f64>>,
    dtd: BandedSym,
    ldl: BandedLdl,
}

impl WhittakerSmoother {
    /// Create a new Whittaker-Eilers smoother and interpolator.
    ///
    /// The smoother is configured through it's `lambda` and it's `order`. `Lambda` controls the smoothness of the data and `order` controls
    /// the order of which the penalities are applied (generally 2 - 4). The smoother can then be configured to weight measurements between 0 and 1
    /// to interpolate (0 weight) or to complete trust (1 weight) the measurement. The smoother can handle equally spaced measurements by simply not passing
    /// an `x_input` or unequally spaced data by providing the sampling times/positions as `x_input`.
    ///
    /// The smoother parameters can be updated using the provided functions to avoid remaking this costly struct. The only time the [WhittakerSmoother] should be
    /// remade is when the data length has changed, or a different sampling rate has been provided.
    ///
    /// # Arguments:
    /// * `lambda`: Controls the smoothing strength, the larger, the smoother.
    /// * `order`: The order of the filter.
    /// * `data_length`: The length of the data which is to be smoothed.
    /// * `x_input`: The time/position at which the y measurement was taken. Used to smooth unequally spaced data. Must be monotonically increasing.
    /// * `weights`: The weight of each y measurement.
    pub fn new(
        lambda: f64,
        order: usize,
        data_length: usize,
        x_input: Option<&Vec<f64>>,
        weights: Option<&Vec<f64>>,
    ) -> Result<WhittakerSmoother, WhittakerError> {
        if data_length < order {
            return Err(WhittakerError::DataTooShort(data_length, order));
        }

        let cloned_vals_x = match x_input {
            Some(x_vec) => {
                if data_length != x_vec.len() {
                    return Err(WhittakerError::LengthMismatch(data_length, x_vec.len()));
                }
                let mut cloned_x_vals = Vec::with_capacity(data_length);
                if data_length > 0 {
                    for i in 0..data_length - 1 {
                        if x_vec[i] >= x_vec[i + 1] {
                            return Err(WhittakerError::NotMonotonicallyIncreasing(i));
                        }
                        if (x_vec[i] - x_vec[i + 1]).abs() < WHITTAKER_X_EPSILON {
                            return Err(WhittakerError::SampleRateError(i));
                        }
                        cloned_x_vals.push(x_vec[i]);
                    }
                    cloned_x_vals.push(x_vec[data_length - 1]);
                }
                Some(cloned_x_vals)
            }
            None => None,
        };

        let weights_vec = match weights {
            Some(weights) => {
                if data_length != weights.len() {
                    return Err(WhittakerError::LengthMismatch(data_length, weights.len()));
                }
                Some(weights.clone())
            }
            None => None,
        };

        let dtd = BandedSym::from_difference_matrix(data_length, order, cloned_vals_x.as_deref());
        let ldl = BandedLdl::factor(&dtd, lambda, weights_vec.as_deref())?;

        Ok(WhittakerSmoother {
            lambda,
            order,
            data_length,
            x_input: cloned_vals_x,
            weights: weights_vec,
            dtd,
            ldl,
        })
    }

    /// Retrieve the smoother's current lambda.
    pub fn get_lambda(&self) -> f64 {
        self.lambda
    }

    /// Retrieve the smoother's current order.
    pub fn get_order(&self) -> usize {
        self.order
    }

    /// Retrieve the length of the smoother's data.
    pub fn get_data_length(&self) -> usize {
        self.data_length
    }

    /// Updates the weights of the data to be smoothed.
    ///
    /// The length of weights should be equal to that of the data you are to smooth. The values of the weights should fall between 0 and 1.
    ///
    /// # Arguments:
    /// * `weights`: The weights of the measurements to be smoothed. The smaller the weight the more the measurement will be ignored. Setting a weight to 0 results in interpolation.
    pub fn update_weights(&mut self, weights: &Vec<f64>) -> Result<(), WhittakerError> {
        if self.data_length != weights.len() {
            return Err(WhittakerError::LengthMismatch(
                self.data_length,
                weights.len(),
            ));
        }

        self.weights = Some(weights.clone());
        self.update_lambda(self.lambda)?;
        Ok(())
    }

    /// Updates the order of the Whittaker-Eilers smoother.
    ///
    /// Efficiently updates the order at which the Whittaker will use to smooth the data.
    ///
    /// # Arguments:
    /// * `order`: The order to smooth.
    pub fn update_order(&mut self, order: usize) -> Result<(), WhittakerError> {
        if self.data_length < order {
            return Err(WhittakerError::DataTooShort(self.data_length, order));
        }

        self.order = order;
        self.dtd =
            BandedSym::from_difference_matrix(self.data_length, order, self.x_input.as_deref());
        self.update_lambda(self.lambda)?;
        Ok(())
    }

    /// Updates the smoothing constant `lambda` of the Whittaker-Eilers smoother.
    ///
    /// Efficiently update the target smoothness of the Whittaker smoother. The larger the `lambda`, the smoother the data.
    ///
    /// # Arguments:
    /// * `lambda`: The smoothing constant of the Whittaker-Eilers smoother.
    pub fn update_lambda(&mut self, lambda: f64) -> Result<(), WhittakerError> {
        self.lambda = lambda;
        self.ldl = BandedLdl::factor(&self.dtd, lambda, self.weights.as_deref())?;
        Ok(())
    }

    /// Run Whittaker-Eilers smoothing and interpolation.
    ///
    /// This function actually runs the solver which results in the smoothed data. If you just wish to continuously smooth
    /// data of different y values with the sample rate remaining the same, simply call this function with different data. Remaking the `WhittakerSmoother` struct
    /// will result in a lot of overhead.
    ///
    /// # Arguments
    /// * `y_input`: The values which are to be smoothed and interpolated by the Whittaker-Eilers smoother.
    ///
    /// # Returns:
    /// The smoothed and interpolated data.
    pub fn smooth(&self, y_input: &[f64]) -> Result<Vec<f64>, WhittakerError> {
        if y_input.len() != self.data_length {
            return Err(WhittakerError::LengthMismatch(
                self.data_length,
                y_input.len(),
            ));
        }
        Ok(self.ldl.solve(y_input, self.weights.as_deref()))
    }

    /// Run parallel Whittaker-Eilers smoothing and interpolation for multiple data series
    ///
    /// Convenience function to smooth many series in parallel. It should only be used when many series need to be smoothed with the same length, values of x,
    /// weights, order, and lambda. If any parameters need to be changed, then the core Whittaker struct would need to be
    /// mutated which makes parallel processing tough without cloning it repeatedly. At this point, it would be easier for the user to handle the parallelization!
    ///
    /// # Arguments
    /// * `y_inputs`: A vec or slice of vecs or slices which are to be smoothed and interpolated by the Whittaker-Eilers smoother.
    ///
    /// # Returns:
    /// The smoothed and interpolated data as a vector of results.
    #[cfg(feature = "rayon")]
    pub fn smooth_parallel<'a, T>(&self, y_inputs: &'a [T]) -> Vec<Result<Vec<f64>, WhittakerError>>
    where
        [T]: IntoParallelRefIterator<'a>,
        <[T] as IntoParallelRefIterator<'a>>::Item: AsRef<[f64]>,
    {
        y_inputs
            .par_iter()
            .map(|y_input| self.smooth(y_input.as_ref()))
            .collect()
    }

    /// Run Whittaker-Eilers smoothing, interpolation and cross validation.
    ///
    /// This function will run the smoother and assess the cross validation error on the result. This is defined in Eilers'
    /// 2003 paper: "A Perfect Smoother".  It involves computing the "hat matrix" or "smoother matrix" which inverses a sparse matrix. The
    /// inverse of a sparse matrix is usually dense, so this function will take much longer to run in comparison to just running `smooth`.
    ///
    /// # Arguments
    /// * `y_input`: The values which are to be smoothed and interpolated and have their cross validation error calculated.
    ///
    /// # Returns:
    /// [CrossValidationResult]: The smoothed data, lambda it was smoothed at, and the cross validation error. Technically square-rooted cross validation error.
    pub fn smooth_and_cross_validate(
        &self,
        y_input: &[f64],
    ) -> Result<CrossValidationResult, WhittakerError> {
        if y_input.len() != self.data_length {
            return Err(WhittakerError::LengthMismatch(
                self.data_length,
                y_input.len(),
            ));
        }

        let smoothed_series = self.smooth(y_input)?;

        if self.data_length > 100 {
            let n = 100;
            let g = (0..n)
                .map(|x| {
                    ((x as f64) * ((self.data_length - 1) as f64 / (n - 1) as f64)).round() as usize
                })
                .collect::<Vec<usize>>();

            let x1_vec = self
                .x_input
                .as_ref()
                .map(|x| g.iter().map(|&idx| x[idx]).collect::<Vec<f64>>());
            let w1_vec = self
                .weights
                .as_ref()
                .map(|w| g.iter().map(|&idx| w[idx]).collect::<Vec<f64>>());
            let lambda1 =
                self.lambda * (n as f64 / self.data_length as f64).powf(2.0 * self.order as f64);

            let dtd1 = BandedSym::from_difference_matrix(n, self.order, x1_vec.as_deref());
            let h1 = match BandedLdl::factor(&dtd1, lambda1, w1_vec.as_deref()) {
                Ok(ldl1) => ldl1.inverse_diagonal(),
                Err(_) => {
                    let hat_matrix = dtd1
                        .to_dense_system(lambda1, w1_vec.as_deref())
                        .lu()
                        .solve(&DMatrix::identity(n, n))
                        .ok_or_else(|| WhittakerError::MatrixNotInvertible)?;
                    hat_matrix.diagonal().iter().copied().collect()
                }
            };

            let mut u = vec![0.0; self.data_length];
            let k = self.data_length / 2;
            let k1 = n / 2;
            u[k - 1] = 1.0;

            let v = self.ldl.solve(&u, None);

            let vk = v[k - 1];
            let h1k1 = h1[k1 - 1];
            let scale = vk / h1k1;
            let idx_scale = (n - 1) as f64 / (self.data_length - 1) as f64;

            let cve = match self.weights.as_ref() {
                Some(weights) => {
                    let mut sum_sq = 0.0;
                    let mut sum_w = 0.0;
                    for (i, ((&y, &s), &w)) in y_input
                        .iter()
                        .zip(smoothed_series.iter())
                        .zip(weights.iter())
                        .enumerate()
                    {
                        let idx = ((i as f64) * idx_scale).round() as usize;
                        let r = (y - s) / (1.0 - w * h1[idx] * scale);
                        sum_sq += r * r * w;
                        sum_w += w;
                    }
                    (sum_sq / sum_w).sqrt()
                }
                None => {
                    let mut sum_sq = 0.0;
                    for (i, (&y, &s)) in y_input.iter().zip(smoothed_series.iter()).enumerate() {
                        let idx = ((i as f64) * idx_scale).round() as usize;
                        let r = (y - s) / (1.0 - h1[idx] * scale);
                        sum_sq += r * r;
                    }
                    (sum_sq / self.data_length as f64).sqrt()
                }
            };

            Ok(CrossValidationResult {
                lambda: self.get_lambda(),
                smoothed: smoothed_series,
                cross_validation_error: cve,
            })
        } else {
            let hat_diag = self.ldl.inverse_diagonal();

            let cve = match self.weights.as_ref() {
                Some(weights) => {
                    let mut sum_sq = 0.0;
                    let mut sum_w = 0.0;
                    for (((&y, &s), &h_ii), &w) in y_input
                        .iter()
                        .zip(smoothed_series.iter())
                        .zip(hat_diag.iter())
                        .zip(weights.iter())
                    {
                        let r = (y - s) / (1.0 - h_ii * w);
                        sum_sq += r * r * w;
                        sum_w += w;
                    }
                    (sum_sq / sum_w).sqrt()
                }
                None => {
                    let mut sum_sq = 0.0;
                    for ((&y, &s), &h_ii) in y_input
                        .iter()
                        .zip(smoothed_series.iter())
                        .zip(hat_diag.iter())
                    {
                        let r = (y - s) / (1.0 - h_ii);
                        sum_sq += r * r;
                    }
                    (sum_sq / self.data_length as f64).sqrt()
                }
            };

            Ok(CrossValidationResult {
                lambda: self.get_lambda(),
                smoothed: smoothed_series,
                cross_validation_error: cve,
            })
        }
    }

    /// Runs Whittaker-Eilers smoothing for a variety of lambdas and selects the optimally smoothed time series.
    ///
    /// This function runs the smoother for lambdas varying from 1e-2 to 1e8 in logarithmic steps of 0.5. It computes the
    /// hat/smoother matrix and finds the optimal lambda for the data. If the time-series exhibits serial correlation the optimal
    /// lambda can be very small and mean the smoothed data doesn't differ from the input data. To avoid this, use `break_serial_correlation = true`
    ///
    /// It will return the smoothed data, lambda, and cross validation error for each lambda tested!
    ///
    /// As the smoother matrix requires the inversion of a sparse matrix (which usually becomes a dense matrix), this code is extremely slow compared to smoothing
    /// with a known lambda. Use sparingly!
    ///
    /// # Arguments
    /// * `y_input`: The values which are to be smoothed, interpolated, and cross validated for a variety of lambdas.
    /// * `break_serial_correlation`: Default here should be `true`. Without it data that exhibits serial correlation is barely smoothed.
    ///
    /// # Returns:
    /// [OptimisedSmoothResult]: The smoothed data, lambda, and error for each tested lambda. Calling get_optimal, returns the best smoothed series.
    pub fn smooth_optimal(
        &mut self,
        y_input: &[f64],
        break_serial_correlation: bool,
    ) -> Result<OptimisedSmoothResult, WhittakerError> {
        let step = 0.5;
        let mut start_lambda_log = (1e-5_f64).log10();
        let end_lambda_log = (1e8_f64).log10();

        let mut optimal_index = 0;
        let mut validation_results = Vec::new();
        let mut min_cve = f64::MAX;

        let mut possible_new_config = if break_serial_correlation {
            let every_n_y_input = every_fifth_element(y_input);

            let new_length = every_n_y_input.len();

            let every_n_x_input = self.x_input.as_ref().map(|x| every_fifth_element(x));

            let every_n_weight = self.weights.as_ref().map(|w| every_fifth_element(w));

            let new_smoother = WhittakerSmoother::new(
                1.0,
                self.order,
                new_length,
                every_n_x_input.as_ref(),
                every_n_weight.as_ref(),
            )?;
            Some((new_smoother, every_n_y_input))
        } else {
            None
        };

        let mut loop_counter = 0;
        while (start_lambda_log - end_lambda_log - step).abs() > 1e-6 {
            let new_lambda = 10_f64.powf(start_lambda_log);

            let res = match possible_new_config.as_mut() {
                Some((new_smoother, y)) => {
                    new_smoother.update_lambda(new_lambda)?;
                    new_smoother.smooth_and_cross_validate(y)?
                }
                None => {
                    self.update_lambda(new_lambda)?;
                    self.smooth_and_cross_validate(y_input)?
                }
            };

            if res.cross_validation_error < min_cve {
                optimal_index = loop_counter;
                min_cve = res.cross_validation_error
            }
            validation_results.push(res);

            start_lambda_log += step;
            loop_counter += 1;
        }

        if break_serial_correlation {
            for res in validation_results.iter_mut() {
                self.update_lambda(res.lambda)?;
                res.smoothed = self.smooth(y_input)?;
            }
        }

        Ok(OptimisedSmoothResult {
            validation_results,
            optimal_index,
        })
    }
}
