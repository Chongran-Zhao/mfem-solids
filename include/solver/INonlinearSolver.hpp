// ============================================================================
// INonlinearSolver.hpp
//
// Interface of the nonlinear solvers of the cases, each solving one load or
// time step of its case, in the NonlinearSolver.hpp of the case folder. It
// is the mfem::Operator that its NewtonSolver solves: each case gives the
// residual and the tangent through Mult and GetGradient. It holds what they
// share: the NewtonSolver, its settings from the solver section of
// config.yaml, the solver of the tangents, GMRES or CG with the
// preconditioner of the case or MUMPS by linear_solver of that section, the
// CG solver of the mass matrix, and the Newton iterations of a step. Newton's method works on
// the vector of the dofs this rank owns, with the norms over all ranks.
//
// Author: Chongran Zhao
// Date: Oct. 14, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#ifndef INONLINEAR_SOLVER_HPP
#define INONLINEAR_SOLVER_HPP

#include <memory>
#include <string>

#include <mfem.hpp>
#include <yaml-cpp/yaml.h>

class INonlinearSolver : public mfem::Operator
{
protected:
   // An operator on num_dofs unknowns, those this rank owns, of the ranks of
   // comm.
   INonlinearSolver(int num_dofs, MPI_Comm comm)
      : mfem::Operator(num_dofs),
        newton_solver(comm)
   {
   }

   // GMRES, FGMRES, or CG for a symmetric positive definite tangent, to
   // 1e-8, below the Newton tolerances, so that Newton keeps its
   // convergence, up to 200 iterations, GMRES and FGMRES without restart,
   // preconditioned by preconditioner, which must outlive it. GMRES tests
   // the preconditioned residual, FGMRES the residual itself.
   static void set_linear_solver(mfem::IterativeSolver &linear_solver, mfem::Solver &preconditioner)
   {
      linear_solver.SetRelTol(1.0e-8);
      linear_solver.SetAbsTol(0.0);
      linear_solver.SetMaxIter(200);
      if (auto *gmres = dynamic_cast<mfem::GMRESSolver *>(&linear_solver))
         gmres->SetKDim(200);
      if (auto *fgmres = dynamic_cast<mfem::FGMRESSolver *>(&linear_solver))
         fgmres->SetKDim(200);
      linear_solver.SetPrintLevel(mfem::IterativeSolver::PrintLevel().Warnings().Errors());
      linear_solver.SetPreconditioner(preconditioner);
   }

   // M a = rhs on the dofs this rank owns, by CG preconditioned by the
   // diagonal of M, a mass matrix, well conditioned once scaled by it.
   static void solve_mass(const mfem::HypreParMatrix &mass, const mfem::Vector &rhs,
                          mfem::Vector &acce)
   {
      mfem::HypreDiagScale mass_jacobi(const_cast<mfem::HypreParMatrix &>(mass));
      mfem::CGSolver mass_solver(mass.GetComm());
      mass_solver.SetRelTol(1.0e-12);
      mass_solver.SetAbsTol(0.0);
      mass_solver.SetMaxIter(1000);
      mass_solver.SetPrintLevel(mfem::IterativeSolver::PrintLevel().Warnings().Errors());
      mass_solver.SetPreconditioner(mass_jacobi);
      mass_solver.SetOperator(mass);
      acce = 0.0;
      mass_solver.Mult(rhs, acce);
   }

   // Newton's method on this operator, with monitor for the residual norms;
   // the tolerances, the maximum of iterations and the solver of the
   // tangents come from the solver section of config.yaml: linear_solver
   // gmres, the default, or cg, for iterative_solver, a GMRESSolver or an
   // FGMRESSolver for gmres, a CGSolver for cg, set by set_linear_solver
   // with the preconditioner of the case, or mumps, for MUMPS. It starts from the vector it is given.
   // iterative_solver and monitor must outlive the Newton iterations;
   // newton_solver only points to them.
   void set_newton_solver(const YAML::Node &solver, mfem::IterativeSolver &iterative_solver,
                          mfem::IterativeSolverMonitor &monitor)
   {
      const std::string name = get_linear_solver_name(solver);
      MFEM_VERIFY(name == "mumps"
                  || (name == "gmres" && (dynamic_cast<mfem::GMRESSolver *>(&iterative_solver)
                                          || dynamic_cast<mfem::FGMRESSolver *>(&iterative_solver)))
                  || (name == "cg" && dynamic_cast<mfem::CGSolver *>(&iterative_solver)),
                  "solver.linear_solver must be gmres, cg (where the case offers it) or mumps,"
                  " not " << name << ".");
      linear_solver = &iterative_solver;
      if (name == "mumps")
      {
         // Without output; the tangents keep the sparsity of the first one,
         // so it orders and analyzes it once and only factorizes the later
         // ones.
         direct_solver = std::make_unique<mfem::MUMPSSolver>(iterative_solver.GetComm());
         direct_solver->SetPrintLevel(0);
         direct_solver->SetReorderingReuse(true);
         linear_solver = direct_solver.get();
      }

      newton_solver.SetOperator(*this);
      newton_solver.SetSolver(*linear_solver);
      newton_solver.SetRelTol(solver["newton_rel_tol"].as<double>());
      newton_solver.SetAbsTol(solver["newton_abs_tol"].as<double>());
      newton_solver.SetMaxIter(solver["newton_max_iter"].as<int>());
      newton_solver.SetPrintLevel(-1);
      newton_solver.iterative_mode = true;
      newton_solver.SetMonitor(monitor);
   }

   // linear_solver of the solver section of config.yaml, gmres without it.
   static std::string get_linear_solver_name(const YAML::Node &solver)
   {
      return solver["linear_solver"] ? solver["linear_solver"].as<std::string>() : "gmres";
   }

   // Whether MUMPS solves the tangents, which then need no preconditioner.
   bool is_direct() const { return direct_solver != nullptr; }

   // The solver of the tangents, GMRES or MUMPS, for a solve of the case
   // outside Newton's method; set by set_newton_solver.
   mfem::Solver &get_linear_solver() const { return *linear_solver; }

   // Newton iterations from sol for zero residual, the empty right-hand side
   // meaning zero; aborts unless they converge, tt being the time of the
   // step. Returns the number of iterations.
   int solve_newton(double tt, mfem::Vector &sol)
   {
      newton_solver.Mult(mfem::Vector(), sol);
      MFEM_VERIFY(newton_solver.GetConverged(), "Newton did not converge at t = " << tt << ".");
      return newton_solver.GetNumIterations();
   }

private:
   mfem::NewtonSolver newton_solver;
   std::unique_ptr<mfem::MUMPSSolver> direct_solver;   // MUMPS, if linear_solver is mumps
   mfem::Solver *linear_solver = nullptr;               // GMRES or CG of the case, or direct_solver
};

#endif
