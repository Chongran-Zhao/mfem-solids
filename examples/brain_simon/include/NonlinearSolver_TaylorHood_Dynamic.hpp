// ============================================================================
// NonlinearSolver_TaylorHood_Dynamic.hpp
//
// Nonlinear solver of driver_TaylorHood_dynamic of brain_simon, that of
// sphere_rotation without its skull elements: the whole brain, CSF and
// ventricles are incompressible, and the rigid skull is the motion of the
// faces of LoadData.
//
// 1. The mesh has regions of their own materials, from MaterialModelData,
//    by element attribute: the mass matrix takes the density of each region,
//    and the preconditioner below its mu and rho_0. With the displacement
//    prescribed on all the surface the incompressible body would leave the
//    pressure defined only up to a constant; the traction-free faces of
//    solver.free_faces, the outer faces of SIMon under no shell, set its
//    level, and must exist.
// 2. The linear systems are solved iteratively. The tangent
//       K = [A  B^T; B  0],   A = c M + alpha_f K_uu,   B = alpha_f K_pu,
//    with c = alpha_m / (beta dt^2), is solved by FGMRES, preconditioned on
//    the right by its block lower triangle,
//       y_u = A^-1 x_u,   y_p = -S^-1 (x_p - B y_u),   S = B A^-1 B^T,
//    with BoomerAMG for A and, for S, the approximation of Cahouet and
//    Chabard of the unsteady Stokes problem. With B = alpha_f D, D the
//    divergence, S = alpha_f^2 D A^-1 D^T: for A ~ c M, the inertia,
//    S ~ (alpha_f^2 / c) L_p[1 / rho_0], and for A ~ alpha_f mu L, the
//    stiffness, S ~ M_p[alpha_f / mu], so that
//       S^-1 ~ M_p[alpha_f / mu]^-1 + (c / alpha_f^2) L_p[1 / rho_0]^-1,
//    where M_p[w] = int w N_c N_d dV and L_p[w] = int w grad N_c . grad N_d
//    dV, of the reference configuration; L_p takes p = 0 on the free faces,
//    the outflow condition of the pressure Poisson problem, which also makes
//    it nonsingular. The first inverse is a Chebyshev smoother of order 4 on
//    the diagonal, the second one V-cycle of BoomerAMG, set up once. The
//    initial acceleration solves M a_0 = r by CG, preconditioned by the
//    diagonal of M.
//    Optional settings of the solver section, for the tests of
//    test_preconditioner: uu_preconditioner, amg (the default), with
//    uu_amg_cycles V-cycles (1), chebyshev, a Chebyshev smoother of order
//    uu_chebyshev_order (4, at most 5) on the diagonal of A, or cg,
//    uu_cg_iterations (10) iterations of CG preconditioned by the diagonal
//    of A, which suit an A ruled by c M; FGMRES takes a preconditioner that
//    changes, as CG is. schur_scale (1) is a factor on the approximation
//    of S^-1.
// 3. Newton's method starts from u_pred, with the prescribed values on the
//    constrained dofs.
// 4. The falx and the tentorium are a membrane on the inner faces
//    "falx_tentorium", MembraneIntegrator with the data of
//    MaterialModelData: its force f_m and tangent K_m join those of the
//    solids in the displacement block, at u_alpha, and its mass, rho
//    thickness on the faces, joins M.
//
// Solves one time step of the mixed displacement-pressure dynamics,
//    M a + F_int(u,p) = F_ext(t),   J(u) = 1 weakly,
// with the generalized-alpha method of second order: both equations hold at
// the intermediate states u_alpha, p_alpha, a_alpha and the time t_alpha,
// and Newmark's formulas give a_{n+1} and v_{n+1} from u_{n+1}; u_{n+1} and
// p_{n+1} are the unknowns of Newton's method. The pressure has no inertia.
// It also computes the initial acceleration. It owns the global assembly, the
// mass matrix, the time method and the solvers; the loop over the time steps
// is left to its caller. It is also the mfem::Operator that its NewtonSolver
// solves, through Mult and GetGradient. The fields are ParGridFunctions, the
// boundary values set on the displacement and the velocity; Newton's method
// works on the vector of the dofs this rank owns, with the norms over all
// ranks.
//
// Author: Chongran Zhao
// Date: Nov. 25, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#ifndef NONLINEAR_SOLVER_TAYLOR_HOOD_DYNAMIC_HPP
#define NONLINEAR_SOLVER_TAYLOR_HOOD_DYNAMIC_HPP

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include <mfem.hpp>
#include <yaml-cpp/yaml.h>

#include "DirichletBoundary.hpp"
#include "GlobalAssembly_Mixed.hpp"
#include "LoadData.hpp"
#include "MaterialModelData.hpp"
#include "MembraneIntegrator.hpp"
#include "NeumannBoundary.hpp"
#include "NonlinearSolver.hpp"
#include "SystemTools.hpp"
#include "TimeMethod_GenAlpha_2nd_Order.hpp"
#include "Vector_3D.hpp"

class NonlinearSolver_TaylorHood_Dynamic : public NonlinearSolver
{
public:
   // Takes the ownership of the global assembly and of the time method, and
   // assembles the mass matrix on space_u and the pressure operators of the
   // preconditioner on space_p; the Newton settings come from the solver
   // section of config.yaml.
   NonlinearSolver_TaylorHood_Dynamic(mfem::ParFiniteElementSpace &space_u,
                                      mfem::ParFiniteElementSpace &space_p,
                                      std::unique_ptr<GlobalAssembly_Mixed> input_global_assembly,
                                      std::unique_ptr<TimeMethod_GenAlpha_2nd_Order> input_time_method,
                                      const YAML::Node &solver)
      : NonlinearSolver(input_global_assembly->get_num_dofs(), input_global_assembly->get_comm()),
        global_assembly(std::move(input_global_assembly)),
        space_u(&space_u),
        time_method(std::move(input_time_method)),
        falx_marker(get_falx_marker(*space_u.GetParMesh())),
        mass(assemble_mass(space_u, falx_marker)),
        membrane_form(&space_u),
        schur_inverse(*this, space_p.GetTrueVSize()),
        preconditioner(global_assembly->get_offsets()),
        linear_solver(global_assembly->get_comm()),
        newton_monitor(global_assembly->get_offsets(), global_assembly->get_comm()),
        sol_n(global_assembly->get_offsets())
   {
      // The membrane of the falx and the tentorium, by the Gauss rule of
      // order 2 elem_order + 1 on its faces.
      membrane_form.AddBoundaryIntegrator(
         new MembraneIntegrator(falx_youngs, falx_poisson, falx_thickness,
                                2 * space_u.GetMaxElementOrder() + 1),
         falx_marker);

      // The pressure dofs of the traction-free faces, on this rank, and
      // their number on all ranks.
      const mfem::ParMesh &mesh = *space_u.GetParMesh();
      mfem::Array<int> free_marker(mesh.bdr_attributes.Size() ? mesh.bdr_attributes.Max() : 0);
      free_marker = 0;
      for (const YAML::Node &face : solver["free_faces"])
      {
         const std::string name = face.as<std::string>();
         MFEM_VERIFY(mesh.bdr_attribute_sets.AttributeSetExists(name),
                     "The mesh has no face \"" << name << "\".");
         const mfem::Array<int> marker = mesh.bdr_attribute_sets.GetAttributeSetMarker(name);
         for (int aa = 0; aa < marker.Size(); aa++)
            free_marker[aa] = free_marker[aa] || marker[aa];
      }
      mfem::Array<int> free_pres_tdofs;
      space_p.GetEssentialTrueDofs(free_marker, free_pres_tdofs);
      int num_free = free_pres_tdofs.Size();
      MPI_Allreduce(MPI_IN_PLACE, &num_free, 1, MPI_INT, MPI_SUM, global_assembly->get_comm());
      MFEM_VERIFY(num_free > 0, "solver.free_faces has no pressure dof; the pressure of the "
                  "incompressible body would be undefined.");

      // M_p[alpha_f / mu] and L_p[1 / rho_0] alpha_f^2 / c, by region, L_p
      // with p = 0 on the free faces; c is set by set_step.
      const double alpha_f = time_method->get_alpha_f();
      const int num_regions = static_cast<int>(region_materials.size());
      mfem::Vector viscous_weight(num_regions), laplace_weight(num_regions);
      for (int aa = 0; aa < num_regions; aa++)
      {
         viscous_weight(aa) = alpha_f / region_materials[aa].mu;
         laplace_weight(aa) = 1.0 / region_materials[aa].density;
      }
      pres_viscous = assemble_pres_operator(space_p, viscous_weight, false);
      pres_laplace = assemble_pres_operator(space_p, laplace_weight, true);
      pres_laplace->EliminateBC(free_pres_tdofs, mfem::Operator::DIAG_ONE);
      viscous_diag.SetSize(pres_viscous->Height());
      pres_viscous->GetDiag(viscous_diag);
      viscous_inverse = std::make_unique<mfem::OperatorChebyshevSmoother>(
         *pres_viscous, viscous_diag, mfem::Array<int>(), 4, pres_viscous->GetComm());
      amg_p.SetPrintLevel(0);

      // A is a vector Laplacian-like operator of 3 components per node.
      amg_u.SetSystemsOptions(3, false);
      amg_u.SetPrintLevel(0);
      const std::string uu_name =
         solver["uu_preconditioner"] ? solver["uu_preconditioner"].as<std::string>() : "amg";
      MFEM_VERIFY(uu_name == "amg" || uu_name == "chebyshev" || uu_name == "cg",
                  "solver.uu_preconditioner must be amg, chebyshev or cg, not " << uu_name << ".");
      if (uu_name == "chebyshev")
         uu_chebyshev_order = solver["uu_chebyshev_order"] ? solver["uu_chebyshev_order"].as<int>() : 4;
      if (uu_name == "cg")
      {
         // A fixed number of iterations: no tolerance, no warnings.
         cg_u = std::make_unique<mfem::CGSolver>(global_assembly->get_comm());
         cg_u->SetRelTol(0.0);
         cg_u->SetAbsTol(0.0);
         cg_u->SetMaxIter(solver["uu_cg_iterations"] ? solver["uu_cg_iterations"].as<int>() : 10);
         cg_u->SetPrintLevel(mfem::IterativeSolver::PrintLevel());
         cg_u->iterative_mode = false;
      }
      amg_u.SetMaxIter(solver["uu_amg_cycles"] ? solver["uu_amg_cycles"].as<int>() : 1);
      schur_scale = solver["schur_scale"] ? solver["schur_scale"].as<double>() : 1.0;
      preconditioner.SetDiagonalBlock(1, &schur_inverse);

      set_linear_solver(linear_solver, preconditioner);
      set_newton_solver(solver, linear_solver, newton_monitor);
   }

   // The initial state at time tt: sets the boundary values of disp and
   // velo, and solves the equation of motion for the initial acceleration,
   //    M a_0 = F_ext(t_0) - F_int(u_0,p_0),
   // on the free dofs; on the constrained ones a_0 = 0, as in MixPERIGEE.
   // pres is p_0, given with u_0.
   void initialize(double tt, mfem::ParGridFunction &disp, mfem::ParGridFunction &velo,
                   mfem::ParGridFunction &acce, mfem::ParGridFunction &pres) override
   {
      const DirichletBoundary &dirichlet = global_assembly->get_dirichlet();
      const NeumannBoundary &neumann = global_assembly->get_neumann();

      dirichlet.apply_fixed_bc(disp);
      dirichlet.apply_fixed_bc(velo);
      if (dirichlet.is_disp_load())
      {
         dirichlet.apply_load_bc(tt, LoadData::disp_loading, disp);
         dirichlet.apply_load_bc(tt, LoadData::velo_loading, velo);
      }
      if (neumann.is_traction_load())
         global_assembly->set_traction_load(tt);

      // rhs = -R_u(u_0,p_0), the displacement block of the residual, and M
      // the identity on the constrained dofs, where rhs is zero.
      mfem::BlockVector sol(global_assembly->get_offsets());
      disp.GetTrueDofs(sol.GetBlock(0));
      pres.GetTrueDofs(sol.GetBlock(1));
      mfem::BlockVector residual(global_assembly->get_offsets());
      global_assembly->assemble_residual(sol, residual);
      add_membrane_force(sol.GetBlock(0), residual.GetBlock(0));
      mfem::Vector rhs(residual.GetBlock(0));
      rhs.Neg();
      global_assembly->set_essential_bdr(rhs);
      mfem::HypreParMatrix constrained_mass(*mass);
      global_assembly->set_essential_bdr(constrained_mass);

      mfem::Vector acce_owned(rhs.Size());
      solve_mass(constrained_mass, rhs, acce_owned);
      acce.SetFromTrueDofs(acce_owned);
   }

   // Solves the step from time_n to time, of input_dt = time - time_n: disp,
   // velo, acce and pres, the state of time_n, become that of time. Returns
   // the number of Newton iterations.
   int solve(double time_n, double time, mfem::ParGridFunction &disp,
             mfem::ParGridFunction &velo, mfem::ParGridFunction &acce,
             mfem::ParGridFunction &pres) override
   {
      mfem::BlockVector sol(global_assembly->get_offsets());
      mfem::Vector velo_owned(sol.GetBlock(0).Size());
      start_step(time_n, time, disp, velo, acce, pres, sol, velo_owned);

      SystemTools::print_block_newton_header();

      // Newton iterations for R_dyn(u_{n+1},p_{n+1}) = 0.
      const int iterations = solve_newton(time_n + dt, sol);

      // a_{n+1} = (u_{n+1} - u_pred) / (beta dt^2),
      // v_{n+1} = v_n + dt ( (1 - gamma) a_n + gamma a_{n+1} ).
      mfem::Vector acce_owned = time_method->get_acce(sol.GetBlock(0), disp_predict, dt);
      velo_owned = time_method->get_velo(velo_owned, acce_n, acce_owned, dt);

      disp.SetFromTrueDofs(sol.GetBlock(0));
      pres.SetFromTrueDofs(sol.GetBlock(1));
      velo.SetFromTrueDofs(velo_owned);
      acce.SetFromTrueDofs(acce_owned);
      return iterations;
   }

   // For test_preconditioner: the first num_solves linear solves of
   // Newton's method on the step from time_n to time, from the state disp,
   // velo, acce and pres of time_n, which are left as they are; each by
   // FGMRES to its tolerance, at most max_iter iterations, with monitor,
   // then the Newton update. Prints for each solve the iterations, the
   // residual ||R - K c|| / ||R|| and the wall-clock time.
   void test_linear_solves(double time_n, double time, const mfem::ParGridFunction &disp,
                           const mfem::ParGridFunction &velo, const mfem::ParGridFunction &acce,
                           const mfem::ParGridFunction &pres, int num_solves, int max_iter,
                           mfem::IterativeSolverMonitor &monitor)
   {
      MFEM_VERIFY(!is_direct(), "test_linear_solves needs solver.linear_solver: gmres.");
      mfem::ParGridFunction disp_work(disp), velo_work(velo), acce_work(acce), pres_work(pres);
      mfem::BlockVector sol(global_assembly->get_offsets());
      mfem::Vector velo_owned(sol.GetBlock(0).Size());
      start_step(time_n, time, disp_work, velo_work, acce_work, pres_work, sol, velo_owned);

      linear_solver.SetMaxIter(max_iter);
      linear_solver.SetPrintLevel(mfem::IterativeSolver::PrintLevel());
      linear_solver.SetMonitor(monitor);
      linear_solver.iterative_mode = false;
      mfem::Vector residual(sol.Size()), incr(sol.Size()), check(sol.Size());
      mfem::StopWatch timer;
      for (int solve_index = 0; solve_index < num_solves; solve_index++)
      {
         Mult(sol, residual);
         mfem::Operator &grad = GetGradient(sol);
         print_negative_diagonal("A", *tangent_uu);
         print_negative_diagonal("M", *mass);
         linear_solver.SetOperator(grad);
         timer.Restart();
         linear_solver.Mult(residual, incr);
         const double seconds = timer.RealTime();
         grad.Mult(incr, check);
         check -= residual;
         const double norm_res = std::sqrt(mfem::InnerProduct(global_assembly->get_comm(), residual, residual));
         const double norm_check = std::sqrt(mfem::InnerProduct(global_assembly->get_comm(), check, check));
         mfem::out << "solve " << solve_index << ": " << linear_solver.GetNumIterations()
                   << " iterations, " << (linear_solver.GetConverged() ? "converged" : "not converged")
                   << ", ||R - K c|| / ||R|| = " << norm_check / norm_res
                   << ", ||R|| = " << norm_res << ", " << seconds << " sec.\n";
         sol -= incr;
      }
   }

   // For test_linear_solves: the number of the negative diagonal entries of
   // matrix, on all ranks, its smallest and largest diagonal entry, and the
   // coordinates of the node of the smallest one.
   void print_negative_diagonal(const char *name, const mfem::HypreParMatrix &matrix) const
   {
      mfem::Vector diag(matrix.Height());
      matrix.GetDiag(diag);
      int num_negative = 0;
      int min_index = 0;
      for (int ii = 0; ii < diag.Size(); ii++)
      {
         num_negative += (diag(ii) < 0.0);
         if (diag(ii) < diag(min_index))
            min_index = ii;
      }
      const MPI_Comm comm = global_assembly->get_comm();
      struct { double value; int rank; } local_min{diag.Size() ? diag(min_index) : 1.0e300,
                                                   mfem::Mpi::WorldRank()}, global_min;
      MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);
      double max_diag = diag.Size() ? diag.Max() : -1.0e300;
      MPI_Allreduce(MPI_IN_PLACE, &max_diag, 1, MPI_DOUBLE, MPI_MAX, comm);
      MPI_Allreduce(MPI_IN_PLACE, &num_negative, 1, MPI_INT, MPI_SUM, comm);
      mfem::out << name << ": " << num_negative << " negative diagonal entries, smallest "
                << global_min.value << ", largest " << max_diag << '\n';
      if (mfem::Mpi::WorldRank() == global_min.rank && num_negative > 0)
      {
         // An element with the node of the true dof min_index, by the local
         // dofs of space_u, byVDIM: the node of local dof ldof is ldof / 3.
         if (matrix.Height() == space_u->GetTrueVSize())
         {
            int node = -1;
            for (int ldof = 0; ldof < space_u->GetVSize() && node < 0; ldof++)
               if (space_u->GetLocalTDofNumber(ldof) == min_index)
                  node = ldof / space_u->GetVDim();
            const mfem::ParMesh &mesh = *space_u->GetParMesh();
            mfem::Array<int> dofs;
            for (int elem = 0; elem < mesh.GetNE() && node >= 0; elem++)
            {
               space_u->GetElementDofs(elem, dofs);
               if (dofs.Find(node) >= 0)
               {
                  mfem::Vector center;
                  const_cast<mfem::ParMesh &>(mesh).GetElementCenter(elem, center);
                  std::cout << "   smallest at true dof " << min_index << " of rank " << global_min.rank
                            << ", in an element of attribute " << mesh.GetAttribute(elem)
                            << ", center " << center(0) << ' ' << center(1) << ' ' << center(2) << std::endl;
                  break;
               }
            }
         }
      }
      MPI_Barrier(comm);
   }

   // Required by MFEM: overrides mfem::Operator::Mult, which NewtonSolver
   // calls at every iteration for the residual.
   // R_dyn(u_{n+1},p_{n+1}), zero on the constrained dofs.
   void Mult(const mfem::Vector &sol, mfem::Vector &residual) const override
   {
      assemble_residual(sol, residual);
      global_assembly->set_essential_bdr(residual);
   }

   // Required by MFEM: overrides mfem::Operator::GetGradient, which
   // NewtonSolver calls at every iteration for the tangent.
   // K_eff(u_{n+1},p_{n+1}), the identity on the constrained dofs; also sets
   // the blocks A and B of the preconditioner.
   mfem::Operator &GetGradient(const mfem::Vector &sol) const override
   {
      tangent = assemble_tangent(sol);
      global_assembly->set_essential_bdr(*tangent);

      // A and B with the displacement constraints, A the identity on them and
      // B without their columns; with MUMPS, none.
      if (!is_direct())
      {
         const mfem::Array<int> ess_tdof_list = global_assembly->get_dirichlet().get_ess_tdof_list();
         tangent_uu->EliminateBC(ess_tdof_list, mfem::Operator::DIAG_ONE);
         delete tangent_pu->EliminateCols(ess_tdof_list);
         if (uu_chebyshev_order > 0)
         {
            uu_diag.SetSize(tangent_uu->Height());
            tangent_uu->GetDiag(uu_diag);
            chebyshev_u = std::make_unique<mfem::OperatorChebyshevSmoother>(
               *tangent_uu, uu_diag, mfem::Array<int>(), uu_chebyshev_order, tangent_uu->GetComm());
            preconditioner.SetDiagonalBlock(0, chebyshev_u.get());
         }
         else if (cg_u)
         {
            jacobi_u = std::make_unique<mfem::HypreSmoother>(*tangent_uu, mfem::HypreSmoother::Jacobi);
            cg_u->SetPreconditioner(*jacobi_u);
            cg_u->SetOperator(*tangent_uu);
            preconditioner.SetDiagonalBlock(0, cg_u.get());
         }
         else
         {
            amg_u.SetOperator(*tangent_uu);
            preconditioner.SetDiagonalBlock(0, &amg_u);
         }
         preconditioner.SetBlock(1, 0, tangent_pu.get());
      }
      return *tangent;
   }

private:
   // M_p[w] or, with is_laplace, L_p[w], with w constant by region.
   static std::unique_ptr<mfem::HypreParMatrix> assemble_pres_operator(
      mfem::ParFiniteElementSpace &space_p, mfem::Vector &weight, bool is_laplace)
   {
      mfem::PWConstCoefficient coeff(weight);
      mfem::ParBilinearForm form(&space_p);
      if (is_laplace)
         form.AddDomainIntegrator(new mfem::DiffusionIntegrator(coeff));
      else
         form.AddDomainIntegrator(new mfem::MassIntegrator(coeff));
      form.Assemble();
      form.Finalize();
      return std::unique_ptr<mfem::HypreParMatrix>(form.ParallelAssemble());
   }

   // Consistent mass M_ab = int rho_0 N_a N_b dV of the displacement, without
   // constraints, with the density of the region of each element, plus
   // int rho thickness N_a N_b dA of the membrane on the faces of
   // falx_marker.
   static std::unique_ptr<mfem::HypreParMatrix> assemble_mass(mfem::ParFiniteElementSpace &space_u,
                                                              mfem::Array<int> &falx_marker)
   {
      mfem::Vector densities(static_cast<int>(region_materials.size()));
      for (int aa = 0; aa < densities.Size(); aa++)
         densities(aa) = region_materials[aa].density;
      mfem::PWConstCoefficient rho(densities);
      mfem::ParBilinearForm mass_form(&space_u);
      mass_form.AddDomainIntegrator(new mfem::VectorMassIntegrator(rho));
      mfem::ConstantCoefficient rho_membrane(falx_density * falx_thickness);
      mass_form.AddBoundaryIntegrator(new mfem::VectorMassIntegrator(rho_membrane), falx_marker);
      mass_form.Assemble();
      mass_form.Finalize();
      return std::unique_ptr<mfem::HypreParMatrix>(mass_form.ParallelAssemble());
   }

   // The marker of the boundary attributes of the faces "falx_tentorium",
   // the membrane of the falx and the tentorium.
   static mfem::Array<int> get_falx_marker(const mfem::ParMesh &mesh)
   {
      MFEM_VERIFY(mesh.bdr_attribute_sets.AttributeSetExists("falx_tentorium"),
                  "The mesh has no face \"falx_tentorium\".");
      return mesh.bdr_attribute_sets.GetAttributeSetMarker("falx_tentorium");
   }

   // Adds f_m(disp), the internal force of the membrane at the displacement
   // disp, to force, both on the displacement dofs this rank owns.
   void add_membrane_force(const mfem::Vector &disp, mfem::Vector &force) const
   {
      membrane_force.SetSize(disp.Size());
      membrane_form.Mult(disp, membrane_force);
      force += membrane_force;
   }

   // -S^-1 ~ -schur_scale (M_p[alpha_f / mu]^-1 + (L_p[1 / rho_0] alpha_f^2 / c)^-1),
   // with one Chebyshev smoother for the first and one V-cycle of BoomerAMG
   // for the second.
   class SchurInverse : public mfem::Solver
   {
   public:
      // size: the pressure dofs this rank owns.
      SchurInverse(const NonlinearSolver_TaylorHood_Dynamic &input_owner, int size)
         : mfem::Solver(size), owner(input_owner), work(size) {}

      void SetOperator(const mfem::Operator &op) override {}

      void Mult(const mfem::Vector &xx, mfem::Vector &yy) const override
      {
         owner.viscous_inverse->Mult(xx, yy);
         owner.amg_p.Mult(xx, work);
         yy += work;
         yy *= -owner.schur_scale;
      }

   private:
      const NonlinearSolver_TaylorHood_Dynamic &owner;
      mutable mfem::Vector work;
   };

   // Sets the step from time_n to time from disp, velo, acce and pres, the
   // state of time_n, and the start of Newton's method, [u_pred; p_n] with
   // the prescribed values of time on the constrained dofs, as in
   // MixPERIGEE, in sol and disp; the Newton increments are zero there.
   // velo_owned is v_n on the dofs this rank owns.
   void start_step(double time_n, double time, mfem::ParGridFunction &disp,
                   mfem::ParGridFunction &velo, mfem::ParGridFunction &acce,
                   mfem::ParGridFunction &pres, mfem::BlockVector &sol, mfem::Vector &velo_owned)
   {
      const DirichletBoundary &dirichlet = global_assembly->get_dirichlet();
      mfem::Vector acce_owned(sol.GetBlock(0).Size());
      disp.GetTrueDofs(sol.GetBlock(0));
      pres.GetTrueDofs(sol.GetBlock(1));
      velo.GetTrueDofs(velo_owned);
      acce.GetTrueDofs(acce_owned);
      set_step(time_n, time - time_n, sol, velo_owned, acce_owned);

      disp.SetFromTrueDofs(disp_predict);
      dirichlet.apply_fixed_bc(disp);
      if (dirichlet.is_disp_load())
         dirichlet.apply_load_bc(time_n + dt, LoadData::disp_loading, disp);
      disp.GetTrueDofs(sol.GetBlock(0));
   }

   // Sets the step from time_n to time_n + input_dt: copies into members what
   // Mult and GetGradient need besides u_{n+1} and p_{n+1}, the known part of
   // Newmark's formula for u_{n+1},
   //    u_pred = u_n + dt v_n + dt^2 (1/2 - beta) a_n,
   // so that a_{n+1} = (u_{n+1} - u_pred) / (beta dt^2), and the traction at
   // t_alpha = t_n + alpha_f dt.
   void set_step(double time_n, double input_dt, const mfem::BlockVector &input_sol_n,
                 const mfem::Vector &input_velo_n, const mfem::Vector &input_acce_n)
   {
      dt = input_dt;
      sol_n = input_sol_n;
      acce_n = input_acce_n;

      disp_predict = time_method->get_disp_predict(input_sol_n.GetBlock(0), input_velo_n, acce_n, dt);

      if (global_assembly->get_neumann().is_traction_load())
         global_assembly->set_traction_load(time_method->get_time_alpha(time_n, dt));

      // L_p[1 / rho_0] alpha_f^2 / c, for the inertial part of S^-1, when
      // dt changes.
      if (dt != inertia_dt)
      {
         const double cc = time_method->get_acce_alpha_factor(dt);
         const double alpha_f = time_method->get_alpha_f();
         pres_inertia = std::make_unique<mfem::HypreParMatrix>(*pres_laplace);
         *pres_inertia *= alpha_f * alpha_f / cc;
         amg_p.SetOperator(*pres_inertia);
         inertia_dt = dt;
      }
   }

   // R_dyn(u_{n+1},p_{n+1}) = R(u_alpha,p_alpha,t_alpha) + [M a_alpha + f_m(u_alpha); 0] at
   // every dof this rank owns, f_m the force of the membrane, with
   //    [u_alpha; p_alpha] = (1 - alpha_f) [u_n; p_n] + alpha_f [u_{n+1}; p_{n+1}],
   //    a_alpha = (1 - alpha_m) a_n + alpha_m (u_{n+1} - u_pred) / (beta dt^2).
   void assemble_residual(const mfem::Vector &sol, mfem::Vector &residual) const
   {
      const mfem::Vector sol_alpha = time_method->get_state_alpha(sol_n, sol);

      // u_{n+1}, the displacement block of sol, not copied.
      const mfem::Vector disp(sol.GetData(), mass->Height());
      const mfem::Vector acce_alpha = time_method->get_acce_alpha(disp, disp_predict, acce_n, dt);

      global_assembly->assemble_residual(sol_alpha, residual);
      mfem::BlockVector residual_blocks(residual, global_assembly->get_offsets());
      mass->AddMult(acce_alpha, residual_blocks.GetBlock(0));
      add_membrane_force(mfem::Vector(sol_alpha.GetData(), mass->Height()), residual_blocks.GetBlock(0));
   }

   // K_eff(u_{n+1},p_{n+1}) = dR_dyn/d(u_{n+1},p_{n+1})
   //    = alpha_m / (beta dt^2) [M 0; 0 0] + alpha_f (K(u_alpha,p_alpha) + [K_m(u_alpha) 0; 0 0])
   // on the dofs this rank owns, K_m the tangent of the membrane, in a new
   // HypreParMatrix, which the caller owns: the mass and the membrane are
   // added to the displacement block, and the blocks are
   // joined with alpha_f on the other three. Keeps A = tangent_uu and
   // B = tangent_pu for the preconditioner.
   std::unique_ptr<mfem::HypreParMatrix> assemble_tangent(const mfem::Vector &sol) const
   {
      const double alpha_f = time_method->get_alpha_f();
      const mfem::Vector sol_alpha = time_method->get_state_alpha(sol_n, sol);

      mfem::Array2D<const mfem::HypreParMatrix *> blocks =
         global_assembly->assemble_tangent_blocks(sol_alpha);
      tangent_uu.reset(mfem::Add(time_method->get_acce_alpha_factor(dt), *mass, alpha_f, *blocks(0, 0)));
      const mfem::Vector disp_alpha(sol_alpha.GetData(), mass->Height());
      const auto &membrane_tangent =
         dynamic_cast<const mfem::HypreParMatrix &>(membrane_form.GetGradient(disp_alpha));
      tangent_uu.reset(mfem::Add(1.0, *tangent_uu, alpha_f, membrane_tangent));
      tangent_pu = std::make_unique<mfem::HypreParMatrix>(*blocks(1, 0));
      *tangent_pu *= alpha_f;
      blocks(0, 0) = tangent_uu.get();
      mfem::Array2D<mfem::real_t> coefficients(2, 2);
      coefficients = alpha_f;
      coefficients(0, 0) = 1.0;
      return std::unique_ptr<mfem::HypreParMatrix>(
         mfem::HypreParMatrixFromBlocks(blocks, &coefficients));
   }

   // The preconditioner points to the AMG solvers and to schur_inverse,
   // which reads dt, the time method and the pressure operators.
   const std::unique_ptr<GlobalAssembly_Mixed> global_assembly;  // R, K and M
   mfem::ParFiniteElementSpace *const space_u;                   // of the displacement, not owned
   const std::unique_ptr<TimeMethod_GenAlpha_2nd_Order> time_method; // alpha_m, alpha_f, gamma, beta
   mfem::Array<int> falx_marker;                                 // the faces of the membrane
   const std::unique_ptr<mfem::HypreParMatrix> mass;             // M of the displacement, assembled once
   mfem::ParNonlinearForm membrane_form;                         // f_m and K_m of the membrane
   mutable mfem::Vector membrane_force;                          // f_m, work space
   std::unique_ptr<mfem::HypreParMatrix> pres_viscous;           // M_p[alpha_f / mu]
   std::unique_ptr<mfem::HypreParMatrix> pres_laplace;           // L_p[1 / rho_0], p = 0 on the free faces
   std::unique_ptr<mfem::HypreParMatrix> pres_inertia;           // L_p[1 / rho_0] alpha_f^2 / c
   double inertia_dt = 0.0;                                      // the dt of pres_inertia
   mfem::Vector viscous_diag;                                    // diagonal of pres_viscous
   std::unique_ptr<mfem::OperatorChebyshevSmoother> viscous_inverse; // pres_viscous^-1, order 4
   mutable std::unique_ptr<mfem::HypreParMatrix> tangent_uu;     // A, constrained
   mutable std::unique_ptr<mfem::HypreParMatrix> tangent_pu;     // B, constrained columns removed
   mutable mfem::HypreBoomerAMG amg_u;                           // A^-1, uu_amg_cycles V-cycles
   int uu_chebyshev_order = 0;                                   // > 0: Chebyshev for A^-1, not amg_u
   mutable mfem::Vector uu_diag;                                 // diagonal of A, for chebyshev_u
   mutable std::unique_ptr<mfem::OperatorChebyshevSmoother> chebyshev_u; // A^-1 by Chebyshev
   std::unique_ptr<mfem::CGSolver> cg_u;                         // A^-1 by CG, if cg
   mutable std::unique_ptr<mfem::HypreSmoother> jacobi_u;        // diagonal of A, for cg_u
   double schur_scale = 1.0;                                     // factor on the approximation of S^-1
   mfem::HypreBoomerAMG amg_p;                                   // pres_inertia^-1
   SchurInverse schur_inverse;                                   // -S^-1
   mutable mfem::BlockLowerTriangularPreconditioner preconditioner;
   mfem::FGMRESSolver linear_solver;                             // solver of the tangent
   SystemTools::BlockNewtonMonitor newton_monitor;               // prints the residual norms of u and p
   mutable std::unique_ptr<mfem::HypreParMatrix> tangent;        // tangent of Newton's method

   // The step being solved, set by set_step.
   double dt = 0.0;                                              // time step
   mfem::BlockVector sol_n;                                      // [u_n; p_n] on the dofs this rank owns
   mfem::Vector acce_n;                                          // a_n on the dofs this rank owns
   mfem::Vector disp_predict;                                    // u_pred on the dofs this rank owns
};

#endif
