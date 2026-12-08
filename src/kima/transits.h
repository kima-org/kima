#pragma once

#include <vector>

#include "kepler.h"
#include "limbdarkfast.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
namespace nb = nanobind;
using namespace nb::literals;

#ifndef MIN
#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#endif
#ifndef MAX
#define MAX(x, y) (((x) > (y)) ? (x) : (y))
#endif

inline double ellpic_bulirsch(double n, double k);
inline double ellec(double k);
inline double ellk(double k);

std::vector<double> rsky(const std::vector<double>& time, double tc, double P, 
                         double a, double inc, double ecc, double omega);
std::vector<double> rsky_new(const std::vector<double>& time, double tc, double P, 
                             double a, double inc, double ecc, double omega);

std::vector<double> quadratic_ld(const std::vector<double>& ds,
                                 double c1, double c2, double p);
