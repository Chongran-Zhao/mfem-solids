// ============================================================================
// test_preconditioner.cpp of brain_simon
//
// Compares preconditioners of FGMRES on the tangents of
// driver_TaylorHood_dynamic, without solving the steps before: from the
// state of the saved step time.restart_step of output.gf, as Restart.hpp
// reads it, the first linear solves of Newton's method of the next step,
// for each variant of the solver section below, the one of config.yaml
// first. For each solve it prints the FGMRES residual every 20 iterations,
// then the iterations, ||R - K c|| / ||R|| and the wall-clock time.
//    mpirun -np 8 ./test_preconditioner config.yaml [num_solves] [max_iter] [only]
// num_solves, 3 by default, the Newton iterations of each variant; max_iter,
// 400 by default, the FGMRES iterations of each solve, restarted every 200;
// only, the variants whose names contain it, all by default.
//
// Author: Chongran Zhao
// Date: Dec. 2, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <mfem.hpp>
#include <yaml-cpp/yaml.h>

#include "DirichletBoundary.hpp"
#include "GlobalAssembly_Mixed.hpp"
#include "LoadData.hpp"
#include "LocalAssembly_Mixed_TaylorHood_Regions.hpp"
#include "MaterialModel.hpp"
#include "MaterialModelData.hpp"
#include "NeumannBoundary.hpp"
#include "NonlinearSolver_TaylorHood_Dynamic.hpp"
#include "Restart.hpp"
#include "TimeMethod_GenAlpha_2nd_Order.hpp"
#include "TimeSteps.hpp"

// Prints the residual of FGMRES every 20 iterations and at the end.
class ResidualMonitor : public mfem::IterativeSolverMonitor
{
public:
   void MonitorResidual(int iteration, mfem::real_t norm, const mfem::Vector &residual,
                        bool is_final) override
   {
      if (iteration == 0)
         first_norm = norm;
      if (iteration % 20 == 0 || is_final)
         mfem::out << "   " << iteration << "   " << norm << "   " << norm / first_norm << '\n';
   }

private:
   double first_norm = 1.0;   // the residual at iteration 0
};

int main(int argc, char *argv[])
{
   mfem::Mpi::Init(argc, argv);
   mfem::Hypre::Init();
   if (!mfem::Mpi::Root())
      mfem::out.Disable();

   const std::filesystem::path yaml_file =
      (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("config.yaml");
   const int num_solves = (argc > 2) ? std::stoi(argv[2]) : 3;
   const int max_iter = (argc > 3) ? std::stoi(argv[3]) : 400;
   const std::string only = (argc > 4) ? argv[4] : "";
   const YAML::Node config = YAML::LoadFile(yaml_file.string());

   // The motion of the skull, as in the driver.
   const YAML::Node loading = config["loading"];
   const double length_scale = config["mesh"]["length_scale"].as<double>();
   std::array<double, 3> center = loading["center"].as<std::array<double, 3>>();
   for (double &coord : center)
      coord *= length_scale;
   LoadData::read_motion(loading["motion_file"].as<std::string>(),
                         loading["translation_curves"].as<std::array<int, 3>>(),
                         loading["rotation_curves"].as<std::array<int, 3>>(), length_scale,
                         center, loading["substeps"].as<int>());

   // The mesh and the state of the saved step.
   const std::filesystem::path results_dir = config["output"]["gf"].as<std::string>();
   const int restart_step = config["time"]["restart_step"] ? config["time"]["restart_step"].as<int>() : 0;
   MFEM_VERIFY(restart_step > 0, "test_preconditioner needs time.restart_step > 0.");
   const TimeSteps time_steps(config["time"]);
   const double time_n = time_steps.get_time(restart_step);
   const double time = time_steps.get_time(restart_step + 1);

   mfem::Mesh serial_mesh(config["mesh"]["output"].as<std::string>());
   check_region_names(serial_mesh);
   serial_mesh = read_restart_mesh(results_dir, serial_mesh);
   std::vector<int> partitioning = contiguous_partitioning(serial_mesh.GetNE(), mfem::Mpi::WorldSize());
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partitioning.data());

   const int dim = mesh.Dimension();
   const int elem_order = config["space"]["elem_order"].as<int>();
   mfem::H1_FECollection fec_u(elem_order, dim), fec_p(elem_order - 1, dim);
   mfem::ParFiniteElementSpace space_u(&mesh, &fec_u, dim, mfem::Ordering::byVDIM);
   mfem::ParFiniteElementSpace space_p(&mesh, &fec_p);

   mfem::ParGridFunction disp(&space_u), velo(&space_u), acce(&space_u), pres(&space_p);
   read_restart_field(results_dir, "disp", restart_step, serial_mesh, partitioning, disp);
   read_restart_field(results_dir, "velo", restart_step, serial_mesh, partitioning, velo);
   read_restart_field(results_dir, "acce", restart_step, serial_mesh, partitioning, acce);
   read_restart_field(results_dir, "pres", restart_step, serial_mesh, partitioning, pres);
   serial_mesh.Clear();

   mfem::out << "Step " << restart_step + 1 << ", t = " << time << ", from step " << restart_step
             << " of " << results_dir << "; " << space_u.GlobalTrueVSize() << " + "
             << space_p.GlobalTrueVSize() << " unknowns.\n";

   // The variants: the solver section of config.yaml, then the changes of
   // each below to it.
   const double alpha_f = TimeMethod_GenAlpha_2nd_Order(config["time_method"]["rho_inf"].as<double>()).get_alpha_f();
   std::vector<std::pair<std::string, YAML::Node>> variants;
   auto add_variant = [&](const std::string &name, const YAML::Node &changes)
   {
      YAML::Node solver = YAML::Clone(config["solver"]);
      solver["linear_solver"] = "gmres";
      for (const auto &change : changes)
         solver[change.first.as<std::string>()] = change.second;
      variants.emplace_back(name, solver);
   };
   YAML::Node no_change(YAML::NodeType::Map);
   add_variant("config.yaml", no_change);
   YAML::Node old_schur;
   old_schur["uu_preconditioner"] = "amg";
   old_schur["uu_amg_cycles"] = 1;
   old_schur["schur_scale"] = alpha_f * alpha_f;
   add_variant("amg x1, S^-1 without the alpha_f^2 fix (before Dec. 2)", old_schur);
   for (int cycles : {1, 2})
   {
      YAML::Node changes;
      changes["uu_preconditioner"] = "amg";
      changes["uu_amg_cycles"] = cycles;
      add_variant("amg x" + std::to_string(cycles), changes);
   }
   YAML::Node chebyshev;
   chebyshev["uu_preconditioner"] = "chebyshev";
   chebyshev["uu_chebyshev_order"] = 5;
   add_variant("chebyshev order 5", chebyshev);
   for (int iterations : {5, 10, 20})
   {
      YAML::Node changes;
      changes["uu_preconditioner"] = "cg";
      changes["uu_cg_iterations"] = iterations;
      add_variant("cg x" + std::to_string(iterations), changes);
   }

   ResidualMonitor monitor;
   for (const auto &[name, solver] : variants)
   {
      if (name.find(only) == std::string::npos)
         continue;
      mfem::out << std::string(74, '=') << '\n' << name << '\n';

      // A nonlinear solver as in the driver, with this solver section.
      auto dirichlet = std::make_unique<DirichletBoundary>(config["Dirichlet"], space_u);
      auto neumann = std::make_unique<NeumannBoundary>(config["Neumann"], space_u,
                                                       LoadData::surface_traction);
      std::vector<std::unique_ptr<const MaterialModel>> materials;
      for (int attribute = 1; attribute <= static_cast<int>(region_materials.size()); attribute++)
         materials.push_back(set_material_model(attribute));
      auto local_assembly = std::make_unique<LocalAssembly_Mixed_TaylorHood_Regions>(std::move(materials));
      local_assembly->set_quad_order(config["space"]["quad_order"].as<int>());
      auto global_assembly = std::make_unique<GlobalAssembly_Mixed>(
         space_u, space_p, std::move(local_assembly), std::move(dirichlet), std::move(neumann));
      auto time_method =
         std::make_unique<TimeMethod_GenAlpha_2nd_Order>(config["time_method"]["rho_inf"].as<double>());
      NonlinearSolver_TaylorHood_Dynamic nonlinear_solver(space_u, space_p, std::move(global_assembly),
                                                          std::move(time_method), solver);

      nonlinear_solver.test_linear_solves(time_n, time, disp, velo, acce, pres, num_solves, max_iter,
                                          monitor);
   }
   mfem::out << std::string(74, '=') << '\n';
   return 0;
}
