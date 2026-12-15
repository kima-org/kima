#pragma once

#include <vector>
#include <memory>
#include <typeinfo>
#include <Eigen/Dense>
#include "DNest4.h"
#include "Data.h"
#include "ConditionalPrior.h"
#include "utils.h"
#include "kepler.h"
#include "AMDstability.h"

using namespace std;
using namespace DNest4;

// for nanobind
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
namespace nb = nanobind;
using namespace nb::literals;
#include "nb_shared.h"


class KIMA_API GAIAmodel
{
    public:
        /// Fix the number of planets? (by default, yes)
        bool fix {true};
        /// Maximum number of planets (by default 1)
        int npmax {1};
        /// The Gaia dataset
        GAIAdata data;

        /// Whether to use thiele_innes parametrisation
        bool thiele_innes {false};

    protected:
        /// use a Student-t distribution for the likelihood (instead of Gaussian)
        bool studentt {false};

        /// whether to print parameters indexing at 0 or 1
        int index_from {1};
        
        /// stellar mass (in units of Msun)
        double star_mass = 1.0;

        /// RA and DEC of target (in degrees)
        double RA = 0.0;
        double DEC = 0.0;

        /// Whether to analytically marginalise the linear baseline parameters
        /// (da, dd, mua, mud, parallax, and accela/acceld/jerka/jerkd if used)
        /// under Gaussian priors
        bool marginalise_baseline {false};

    private:

        DNest4::RJObject<GAIAConditionalPrior> planets =
            DNest4::RJObject<GAIAConditionalPrior>(7, npmax, fix, GAIAConditionalPrior());
            
        using distribution = std::shared_ptr<DNest4::ContinuousDistribution>;

        double da; 
        double dd;
        double mua;
        double mud;
        double plx;

        // Parameters for accelerations if using
        double accela;
        double acceld;
        double jerka;
        double jerkd;
        
        double nu;
        double jitter;

        // Parameters of the scan-angle bias modelling if set
        std::vector<double> Ak;
        std::vector<double> thetak;

        // Parameters for the known object, if set. Use geometric parameters rather than thiele_innes
        // double KO_P, KO_K, KO_e, KO_phi, KO_w;
        std::vector<double> KO_P;
        std::vector<double> KO_a;
        std::vector<double> KO_e;
        std::vector<double> KO_phi;
        std::vector<double> KO_w;
        std::vector<double> KO_cosi;
        std::vector<double> KO_W;

        // Parameters for the transiting planet, if set
        std::vector<double> TR_P;
        std::vector<double> TR_a;
        std::vector<double> TR_e;
        std::vector<double> TR_Tc;
        std::vector<double> TR_w;
        std::vector<double> TR_cosi;
        std::vector<double> TR_W;

        // The signal
        std::vector<double> mu, mu_bkg;
                            
        void calculate_mu();
        void calculate_mu_bkg();
        void add_known_object();
        void remove_known_object();
        void add_transiting_planet();
        void remove_transiting_planet();

        // priors of the linear baseline parameters, in design-matrix column order
        std::vector<distribution> baseline_priors() const;
        // row i of the design matrix of the linear baseline parameters
        void baseline_design_row(size_t i, double* x) const;
        double marginalised_log_likelihood_Gaussian() const;

        unsigned int staleness;


    public:
        GAIAmodel() {};
        GAIAmodel(bool fix, int npmax, GAIAdata& data) : fix(fix), npmax(npmax), data(data), thiele_innes(false) {
            initialize_from_data(data);
        };
        GAIAmodel(bool fix, int npmax, GAIAdata& data, bool thiele_innes) : fix(fix), npmax(npmax), data(data), thiele_innes(thiele_innes) {
            initialize_from_data(data);
            if (thiele_innes) {
                auto conditional = planets.get_conditional_prior();
                conditional->use_thiele_innes();
            }
        };

        void initialize_from_data(GAIAdata& data);

        // priors for parameters *not* belonging to the planets

        // Prior for the extra white noise (jitter).
        distribution Jprior;
        /// prior for student-t degree of freedom
        distribution nu_prior;

        ///Whether to include a model of the scan-angle dependent signal from a close binary (see Holl et al. 2023)
        bool scan_dep_signal {false};
        bool get_scan_dep_signal() { return scan_dep_signal; }
        ///number of components of the scan-angle dependent signal model up to 3?
        size_t n_scan_dep_components {0};
        size_t get_n_scan_dep_components() { return n_scan_dep_components; }
        /// set the number of components
        void set_scan_dep_signal(size_t n_scan_dep_components);


        std::vector<distribution> Ak_prior;
        std::vector<distribution> thetak_prior;

        ///Whether to use an acceleration solution (i.e. 7-parameter or 9-parameter rather than the default 5-parameter solution)
        bool acceleration {false};
        bool jerk {false};
        size_t n_baseline_params {5};
        size_t get_n_baseline_params() { return n_baseline_params; }
        void set_baseline_model(size_t n_baseline_params);

        /// Conditional Gaussian posterior (mean, covariance) of the marginalised
        /// parameters, ordered [da, dd, mua, mud, (accela, acceld, (jerka, jerkd))]
        std::tuple<std::vector<double>, std::vector<std::vector<double>>>
        get_conditional_marginalised(std::vector<double> parameters);

        distribution accela_prior;
        distribution acceld_prior;
        distribution jerka_prior;
        distribution jerkd_prior;
        
        //priors for astrometric solution
        distribution da_prior;
        distribution dd_prior;
        distribution mua_prior;
        distribution mud_prior;
        distribution plx_prior;
        
        
        /* KO mode! */
        
        bool known_object {false};
        bool get_known_object() { return known_object; }

        /// how many known objects
        size_t n_known_object {0};
        size_t get_n_known_object() { return n_known_object; }

        void set_known_object(size_t known_object);
        // priors for KO mode!
        std::vector<distribution> KO_Pprior;
        std::vector<distribution> KO_aprior;
        std::vector<distribution> KO_eprior;
        std::vector<distribution> KO_phiprior;
        std::vector<distribution> KO_wprior;
        std::vector<distribution> KO_cosiprior;
        std::vector<distribution> KO_Wprior;        


        /* Transiting planets! */

        /// include extra Keplerian curve(s) for transiting planet(s)?
        bool transiting_planet {false};
        bool get_transiting_planet() { return transiting_planet; }

        /// how many transiting planets
        size_t n_transiting_planet {0};
        size_t get_n_transiting_planet() { return n_transiting_planet; }

        void set_transiting_planet(size_t transiting_planet);

        std::vector<distribution> TR_Pprior;
        std::vector<distribution> TR_aprior;
        std::vector<distribution> TR_eprior;
        std::vector<distribution> TR_Tcprior;
        std::vector<distribution> TR_wprior;
        std::vector<distribution> TR_cosiprior;
        std::vector<distribution> TR_Wprior;


        GAIAConditionalPrior* get_conditional_prior() {
            return planets.get_conditional_prior();
        }
        void set_conditional_prior(const GAIAConditionalPrior &conditional) {
            planets = DNest4::RJObject<GAIAConditionalPrior>(7, npmax, fix, conditional);
        }

        /// @brief Generate a point from the prior.
        void from_prior(DNest4::RNG& rng);
        
        /// @brief Set the default priors
        void setPriors();
        
        /// @brief Save the setup of this model
        void save_setup();

        /// @brief Do Metropolis-Hastings proposals.
        double perturb(DNest4::RNG& rng);

        /// @brief log-likelihood function
        double log_likelihood() const;

        /// @brief Get the log-likelihood for a set of parameters
        double get_log_likelihood(std::vector<double>);

        // Print parameters to stream
        void print(std::ostream& out) const;

        // Return string with column information
        std::string description() const;

        // Directory where the model runs
        std::string directory = "";

};

