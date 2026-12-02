// ============================================================================
// post_metrics.cpp of brain_simon
//
// The injury and deformation metrics of Giudice et al. (2019), Ann. Biomed.
// Eng. 47:1855-1872, from the fields driver_TaylorHood_dynamic saved, over
// the brain: the elements and vertices of the cerebrum, the cerebellum and
// the brain stem, not of the CSF and the ventricles.
//
// Elements, as SIMon's one-point hexahedra of LS-Dyna, whose strain is the
// logarithmic strain of the element average of the velocity gradient: here
// the Hencky strain H = 1/2 ln C, averaged over the element with its
// quadrature rule, gives the maximum principal strain of the element at a
// step, eps_1^e = lambda_max(H_avg^e), and its peak over the steps,
//    eps_peak^e = max_t eps_1^e(t).
//    MPS95    the 95th percentile of eps_peak^e over the elements, linear
//             between ranks, globally and by part;
//    CSDM-25  the volume fraction of the elements of eps_peak^e > 0.25.
// Each is computed from every saved step, and from the steps every
// sample_interval in time only, as SIMon's d3plot every 1 ms.
//
// Vertices: the displacement relative to the rigid skull,
//    u_rel = x - c(t) - R(t) (X - c_0),
// of the motion LoadData integrates, and its peak magnitude over the steps,
// u_peak = max_t |u_rel|; the mean and the standard deviation of u_peak
// over num_nodes vertices spread evenly through the brain, the vertex
// nearest the center of each cell of a uniform grid, and over all the
// vertices of the brain. The 204 nodes of the paper are not published.
//
// It runs on MPI ranks, each reading every num_ranks-th saved step; the
// peaks are reduced over the ranks. Rank 0 writes, into output.metrics:
//    metrics.csv   the metrics, as in Table 2 of the paper;
//    history.csv   at each saved step the 95th percentile of eps_1^e(t) and
//                  the mean of |u_rel| over the brain vertices;
//    nodes.csv     the vertices of the even subset, their coordinates;
//    peak/         a ParaView collection of eps_peak^e and u_peak.
// The saved steps must be every step, output.gf_interval = 1, for the
// peaks of every step.
//
// Author: Chongran Zhao
// Date: Dec. 2, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mfem.hpp>
#include <yaml-cpp/yaml.h>

#include "LoadData.hpp"
#include "LocalAssemblyTools.hpp"
#include "MaterialModelData.hpp"
#include "SystemTools.hpp"
#include "Tensor2_3D.hpp"

namespace
{
// The parts of the brain, by the prefix of their names in MaterialModelData.
const std::array<std::string, 3> brain_parts = {"CEREBRUM", "CEREBELLUM", "BSTEM"};

// The part of an element attribute, -1 if not of the brain.
int get_part(int attribute)
{
   const std::string &name = get_region_material(attribute).name;
   for (int pp = 0; pp < static_cast<int>(brain_parts.size()); pp++)
   {
      const std::string &part = brain_parts[pp];
      if (name.compare(0, part.size(), part) == 0 && name.size() > part.size()
          && name[part.size()] == '-')
         return pp;
   }
   return -1;
}

// The pth percentile of values, linear between the sorted values.
double get_percentile(std::vector<double> values, double pp)
{
   MFEM_VERIFY(!values.empty(), "No values for a percentile.");
   std::sort(values.begin(), values.end());
   const double rank = pp / 100.0 * (values.size() - 1);
   const std::size_t low = static_cast<std::size_t>(std::floor(rank));
   const std::size_t high = std::min(low + 1, values.size() - 1);
   return values[low] + (rank - low) * (values[high] - values[low]);
}

// The Hencky strain 1/2 ln C of a symmetric positive definite C.
mfem::DenseMatrix get_hencky(const mfem::DenseMatrix &C)
{
   double lambda[3], vec[9];
   C.CalcEigenvalues(lambda, vec);
   mfem::DenseMatrix H(3);
   H = 0.0;
   for (int kk = 0; kk < 3; kk++)
   {
      const double coeff = 0.5 * std::log(lambda[kk]);
      for (int ii = 0; ii < 3; ii++)
         for (int jj = 0; jj < 3; jj++)
            H(ii, jj) += coeff * vec[3 * kk + ii] * vec[3 * kk + jj];
   }
   return H;
}

// The largest eigenvalue of a symmetric matrix.
double get_max_eigenvalue(const mfem::DenseMatrix &A)
{
   double lambda[3], vec[9];
   A.CalcEigenvalues(lambda, vec);
   return std::max({lambda[0], lambda[1], lambda[2]});
}

// Mean and sample standard deviation.
std::pair<double, double> get_mean_sd(const std::vector<double> &values)
{
   double sum = 0.0;
   for (const double value : values)
      sum += value;
   const double mean = sum / values.size();
   double sq = 0.0;
   for (const double value : values)
      sq += (value - mean) * (value - mean);
   return {mean, std::sqrt(sq / std::max<std::size_t>(values.size() - 1, 1))};
}
}   // namespace

int main(int argc, char *argv[])
{
   mfem::Mpi::Init(argc, argv);
   if (!mfem::Mpi::Root())
      mfem::out.Disable();
   const int rank = mfem::Mpi::WorldRank();
   const int num_ranks = mfem::Mpi::WorldSize();

   // 1. Read config.yaml and the motion of the skull, as the driver does.
   const std::filesystem::path yaml_file =
      (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("config.yaml");
   const YAML::Node config = YAML::LoadFile(yaml_file.string());
   const YAML::Node loading = config["loading"];
   const double length_scale = config["mesh"]["length_scale"].as<double>();
   std::array<double, 3> center = loading["center"].as<std::array<double, 3>>();
   for (double &coord : center)
      coord *= length_scale;
   LoadData::read_motion(loading["motion_file"].as<std::string>(),
                         loading["translation_curves"].as<std::array<int, 3>>(),
                         loading["rotation_curves"].as<std::array<int, 3>>(), length_scale,
                         center, loading["substeps"].as<int>());
   const YAML::Node output = config["output"];
   const int num_nodes = output["metrics_nodes"].as<int>();
   const double sample_interval = output["metrics_sample_interval"].as<double>();
   const int quad_order = config["space"]["quad_order"].as<int>();

   // 2. The mesh of the results and the saved steps, step,time,dt,iterations.
   const std::filesystem::path results_dir = output["gf"].as<std::string>();
   const std::string mesh_file = (results_dir / "mesh.mesh").string();
   mfem::Mesh mesh(mesh_file);
   SystemTools::print_mesh(mesh_file, mesh);
   std::ifstream time_file(results_dir / "time.csv");
   MFEM_VERIFY(time_file, "Cannot open " << (results_dir / "time.csv").string()
               << "; run the driver first.");
   std::vector<std::pair<int, double>> steps;
   std::string line;
   std::getline(time_file, line);
   while (std::getline(time_file, line))
   {
      std::istringstream row(line);
      std::string step_entry, time_entry;
      std::getline(row, step_entry, ',');
      std::getline(row, time_entry, ',');
      steps.emplace_back(std::stoi(step_entry), std::stod(time_entry));
   }
   const int num_steps = static_cast<int>(steps.size());
   // A step is also a sample if its time is a multiple of sample_interval.
   auto is_sample = [&](double time)
   {
      const double ratio = time / sample_interval;
      return std::abs(ratio - std::round(ratio)) < 1.0e-6;
   };

   // 3. The elements and vertices of the brain, the element volumes.
   const int num_elems = mesh.GetNE();
   std::vector<int> elem_part(num_elems);
   std::vector<double> elem_volume(num_elems, 0.0);
   std::vector<char> is_brain_vertex(mesh.GetNV(), 0);
   for (int ee = 0; ee < num_elems; ee++)
   {
      elem_part[ee] = get_part(mesh.GetAttribute(ee));
      if (elem_part[ee] < 0)
         continue;
      mfem::ElementTransformation &elem_map = *mesh.GetElementTransformation(ee);
      const mfem::IntegrationRule &rule = mfem::IntRules.Get(mesh.GetElementGeometry(ee), quad_order);
      for (int qq = 0; qq < rule.GetNPoints(); qq++)
      {
         elem_map.SetIntPoint(&rule.IntPoint(qq));
         elem_volume[ee] += rule.IntPoint(qq).weight * elem_map.Weight();
      }
      mfem::Array<int> verts;
      mesh.GetElementVertices(ee, verts);
      for (const int vv : verts)
         is_brain_vertex[vv] = 1;
   }
   std::vector<int> brain_vertices;
   for (int vv = 0; vv < mesh.GetNV(); vv++)
      if (is_brain_vertex[vv])
         brain_vertices.push_back(vv);

   // The even subset: the vertex nearest the center of each occupied cell of
   // a uniform grid, the cell size bisected until num_nodes cells are occupied.
   std::array<double, 3> low, high;
   low.fill(std::numeric_limits<double>::max());
   high.fill(std::numeric_limits<double>::lowest());
   for (const int vv : brain_vertices)
      for (int dd = 0; dd < 3; dd++)
      {
         low[dd] = std::min(low[dd], mesh.GetVertex(vv)[dd]);
         high[dd] = std::max(high[dd], mesh.GetVertex(vv)[dd]);
      }
   auto pick = [&](double size)
   {
      std::map<std::array<long, 3>, std::pair<double, int>> cells;
      for (const int vv : brain_vertices)
      {
         const double *xx = mesh.GetVertex(vv);
         std::array<long, 3> key;
         double dist = 0.0;
         for (int dd = 0; dd < 3; dd++)
         {
            key[dd] = static_cast<long>(std::floor((xx[dd] - low[dd]) / size));
            const double mid = low[dd] + (key[dd] + 0.5) * size;
            dist += (xx[dd] - mid) * (xx[dd] - mid);
         }
         auto found = cells.find(key);
         if (found == cells.end() || dist < found->second.first)
            cells[key] = {dist, vv};
      }
      std::vector<int> picked;
      for (const auto &[key, entry] : cells)
         picked.push_back(entry.second);
      return picked;
   };
   double size_low = 1.0e-4, size_high = 0.0;
   for (int dd = 0; dd < 3; dd++)
      size_high = std::max(size_high, high[dd] - low[dd]);
   std::vector<int> subset = pick(size_high);
   for (int it = 0; it < 60 && static_cast<int>(subset.size()) != num_nodes; it++)
   {
      const double size = 0.5 * (size_low + size_high);
      subset = pick(size);
      if (static_cast<int>(subset.size()) > num_nodes)
         size_low = size;
      else
         size_high = size;
   }

   // 4. The peaks over the steps of this rank.
   std::vector<double> peak_all(num_elems, 0.0), peak_sample(num_elems, 0.0);
   std::vector<double> peak_disp(mesh.GetNV(), 0.0);
   std::vector<double> hist_mps(num_steps, 0.0), hist_disp(num_steps, 0.0);
   mfem::Array<int> vdofs;
   mfem::Vector elem_disp;
   mfem::DenseMatrix dN_dxi, dN_dX, C(3), H_avg(3), H(3);
   for (int ss = rank; ss < num_steps; ss += num_ranks)
   {
      const auto [step, time] = steps[ss];
      std::ostringstream name;
      name << "disp_" << std::setw(4) << std::setfill('0') << step << ".gf";
      std::ifstream gf_file(results_dir / name.str());
      MFEM_VERIFY(gf_file, "Cannot open " << (results_dir / name.str()).string() << '.');
      mfem::GridFunction disp(&mesh, gf_file);
      const mfem::FiniteElementSpace &fespace = *disp.FESpace();
      const bool sample = is_sample(time);

      std::vector<double> eps_now;
      for (int ee = 0; ee < num_elems; ee++)
      {
         if (elem_part[ee] < 0)
            continue;
         const mfem::FiniteElement &elem = *fespace.GetFE(ee);
         mfem::ElementTransformation &elem_map = *mesh.GetElementTransformation(ee);
         const mfem::IntegrationRule &rule = mfem::IntRules.Get(elem.GetGeomType(), quad_order);
         fespace.GetElementVDofs(ee, vdofs);
         disp.GetSubVector(vdofs, elem_disp);
         dN_dxi.SetSize(elem.GetDof(), 3);
         dN_dX.SetSize(elem.GetDof(), 3);
         H_avg = 0.0;
         for (int qq = 0; qq < rule.GetNPoints(); qq++)
         {
            const mfem::IntegrationPoint &ip = rule.IntPoint(qq);
            elem_map.SetIntPoint(&ip);
            elem.CalcDShape(ip, dN_dxi);
            mfem::Mult(dN_dxi, elem_map.InverseJacobian(), dN_dX);
            const Tensor2_3D F = LocalAssemblyTools::get_deformation_gradient(elem_disp, dN_dX);
            for (int ii = 0; ii < 3; ii++)
               for (int jj = 0; jj < 3; jj++)
               {
                  double sum = 0.0;
                  for (int kk = 0; kk < 3; kk++)
                     sum += F(kk, ii) * F(kk, jj);
                  C(ii, jj) = sum;
               }
            H = get_hencky(C);
            H_avg.Add(ip.weight * elem_map.Weight() / elem_volume[ee], H);
         }
         const double eps_1 = get_max_eigenvalue(H_avg);
         peak_all[ee] = std::max(peak_all[ee], eps_1);
         if (sample)
            peak_sample[ee] = std::max(peak_sample[ee], eps_1);
         eps_now.push_back(eps_1);
      }
      hist_mps[ss] = get_percentile(eps_now, 95.0);

      // u_rel at the brain vertices, by the vertex dofs of the field.
      const auto [rotation, center_t] = LoadData::get_motion(time);
      double sum_disp = 0.0;
      for (const int vv : brain_vertices)
      {
         fespace.GetVertexVDofs(vv, vdofs);
         const double *XX = mesh.GetVertex(vv);
         std::array<double, 3> arm{XX[0] - center[0], XX[1] - center[1], XX[2] - center[2]};
         double norm2 = 0.0;
         for (int dd = 0; dd < 3; dd++)
         {
            const double moved = center_t[dd] + rotation[3 * dd] * arm[0]
                                 + rotation[3 * dd + 1] * arm[1] + rotation[3 * dd + 2] * arm[2];
            const double rel = XX[dd] + disp(vdofs[dd]) - moved;
            norm2 += rel * rel;
         }
         const double norm = std::sqrt(norm2);
         peak_disp[vv] = std::max(peak_disp[vv], norm);
         sum_disp += norm;
      }
      hist_disp[ss] = sum_disp / brain_vertices.size();

      std::ostringstream report;
      report << "  rank " << rank << ": step " << step << ", t = " << time
             << (sample ? " (sample)" : "") << ", MPS95 now " << hist_mps[ss] << '\n';
      std::cout << report.str() << std::flush;
   }

   // 5. Reduce over the ranks.
   MPI_Allreduce(MPI_IN_PLACE, peak_all.data(), num_elems, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
   MPI_Allreduce(MPI_IN_PLACE, peak_sample.data(), num_elems, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
   MPI_Allreduce(MPI_IN_PLACE, peak_disp.data(), mesh.GetNV(), MPI_DOUBLE, MPI_MAX,
                 MPI_COMM_WORLD);
   MPI_Allreduce(MPI_IN_PLACE, hist_mps.data(), num_steps, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
   MPI_Allreduce(MPI_IN_PLACE, hist_disp.data(), num_steps, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
   if (!mfem::Mpi::Root())
      return 0;

   // 6. The metrics, from every step and from the samples.
   const std::filesystem::path metrics_dir = output["metrics"].as<std::string>();
   std::filesystem::create_directories(metrics_dir);
   std::ofstream metrics(metrics_dir / "metrics.csv");
   metrics << std::setprecision(6) << "metric,every_step,every_" << sample_interval << "_s\n";
   for (int pp = -1; pp < static_cast<int>(brain_parts.size()); pp++)
   {
      std::vector<double> all, sampled;
      for (int ee = 0; ee < num_elems; ee++)
         if (elem_part[ee] >= 0 && (pp < 0 || elem_part[ee] == pp))
         {
            all.push_back(peak_all[ee]);
            sampled.push_back(peak_sample[ee]);
         }
      metrics << "MPS95_" << (pp < 0 ? std::string("global") : brain_parts[pp]) << ','
              << get_percentile(all, 95.0) << ',' << get_percentile(sampled, 95.0) << '\n';
   }
   double volume = 0.0, volume_all = 0.0, volume_sample = 0.0;
   for (int ee = 0; ee < num_elems; ee++)
      if (elem_part[ee] >= 0)
      {
         volume += elem_volume[ee];
         if (peak_all[ee] > 0.25)
            volume_all += elem_volume[ee];
         if (peak_sample[ee] > 0.25)
            volume_sample += elem_volume[ee];
      }
   metrics << "CSDM25," << volume_all / volume << ',' << volume_sample / volume << '\n';
   std::vector<double> disp_subset, disp_all;
   for (const int vv : subset)
      disp_subset.push_back(1.0e3 * peak_disp[vv]);
   for (const int vv : brain_vertices)
      disp_all.push_back(1.0e3 * peak_disp[vv]);
   const auto [mean_subset, sd_subset] = get_mean_sd(disp_subset);
   const auto [mean_all, sd_all] = get_mean_sd(disp_all);
   metrics << "peak_disp_mean_mm_" << subset.size() << "_nodes," << mean_subset << ",\n"
           << "peak_disp_sd_mm_" << subset.size() << "_nodes," << sd_subset << ",\n"
           << "peak_disp_mean_mm_all_" << brain_vertices.size() << "_nodes," << mean_all << ",\n"
           << "peak_disp_sd_mm_all_" << brain_vertices.size() << "_nodes," << sd_all << ",\n";
   metrics.close();

   std::ofstream history(metrics_dir / "history.csv");
   history << std::setprecision(10) << "step,time,MPS95_now,mean_rel_disp_mm\n";
   for (int ss = 0; ss < num_steps; ss++)
      history << steps[ss].first << ',' << steps[ss].second << ',' << hist_mps[ss] << ','
              << 1.0e3 * hist_disp[ss] << '\n';

   std::ofstream nodes(metrics_dir / "nodes.csv");
   nodes << std::setprecision(10) << "vertex,X,Y,Z,peak_disp_mm\n";
   for (const int vv : subset)
   {
      const double *XX = mesh.GetVertex(vv);
      nodes << vv << ',' << XX[0] << ',' << XX[1] << ',' << XX[2] << ',' << 1.0e3 * peak_disp[vv]
            << '\n';
   }

   // The peak fields, for ParaView: eps_peak^e by element, u_peak by vertex,
   // zero outside the brain.
   mfem::L2_FECollection fec_elem(0, mesh.Dimension());
   mfem::FiniteElementSpace space_elem(&mesh, &fec_elem);
   mfem::H1_FECollection fec_node(1, mesh.Dimension());
   mfem::FiniteElementSpace space_node(&mesh, &fec_node);
   mfem::GridFunction peak_strain(&space_elem), peak_strain_sample(&space_elem),
      peak_rel_disp(&space_node), is_subset(&space_node);
   for (int ee = 0; ee < num_elems; ee++)
   {
      peak_strain(ee) = peak_all[ee];
      peak_strain_sample(ee) = peak_sample[ee];
   }
   for (int vv = 0; vv < mesh.GetNV(); vv++)
   {
      peak_rel_disp(vv) = 1.0e3 * peak_disp[vv];
      is_subset(vv) = 0.0;
   }
   for (const int vv : subset)
      is_subset(vv) = 1.0;
   mfem::ParaViewDataCollection collection("peak", &mesh);
   collection.SetPrefixPath(metrics_dir.string());
   collection.SetDataFormat(mfem::VTKFormat::BINARY);
   collection.RegisterField("peak_max_principal_log_strain", &peak_strain);
   collection.RegisterField("peak_max_principal_log_strain_sampled", &peak_strain_sample);
   collection.RegisterField("peak_rel_disp_mm", &peak_rel_disp);
   collection.RegisterField("even_subset_node", &is_subset);
   collection.Save();

   mfem::out << "\nbrain elements " << volume << " m^3 in "
             << std::count_if(elem_part.begin(), elem_part.end(), [](int pp) { return pp >= 0; })
             << " elements, " << brain_vertices.size() << " vertices, even subset "
             << subset.size() << '\n';
   std::ifstream echo(metrics_dir / "metrics.csv");
   mfem::out << echo.rdbuf() << '\n';
   SystemTools::print_saved(metrics_dir);
   return 0;
}
