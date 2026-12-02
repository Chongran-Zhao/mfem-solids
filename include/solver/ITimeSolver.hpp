// ============================================================================
// ITimeSolver.hpp
//
// Interface of the time solvers of the cases, each the loop over the load or
// time steps of its case, in the TimeSolver.hpp of the case folder; it holds
// what they share: the results folder, which rank 0 empties first, with the
// serial mesh of ParMesh::GetSerialMesh saved as <results>/mesh.mesh, whose
// element order is that of the ranks, not that of the mesh file read by the
// driver; the saving of the fields of a step onto that mesh, of step 0, of
// every save_interval-th step and of the last; the line printed when a step
// converges; and, for the dynamics, <results>/time.csv, which lists the
// saved steps. A run restarted from a saved step keeps the results folder
// and its mesh.mesh, on which it goes on saving.
//
// Author: Chongran Zhao
// Date: Oct. 14, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#ifndef ITIME_SOLVER_HPP
#define ITIME_SOLVER_HPP

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <ios>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mfem.hpp>

#include "SystemTools.hpp"

class ITimeSolver
{
public:
   virtual ~ITimeSolver() = default;

protected:
   // The results go to results_dir, which rank 0 empties first and where it
   // saves the serial mesh of mesh, with its named faces; the fields are
   // saved every input_save_interval-th step.
   ITimeSolver(const std::filesystem::path &input_results_dir, mfem::ParMesh &mesh,
               int input_save_interval)
      : results_dir(input_results_dir),
        serial_mesh(mesh.GetSerialMesh(0)),
        save_interval(input_save_interval)
   {
      MFEM_VERIFY(save_interval >= 1, "output.gf_interval must be at least 1.");
      if (mfem::Mpi::Root())
      {
         SystemTools::make_empty_dir(results_dir);
         mesh.bdr_attribute_sets.Copy(serial_mesh.bdr_attribute_sets);
         std::ofstream mesh_file(results_dir / "mesh.mesh");
         mesh_file.precision(16);
         serial_mesh.Print(mesh_file);
      }
      MPI_Barrier(mesh.GetComm());
   }

   // For a run restarted from a saved step: results_dir and its mesh.mesh
   // are kept; input_serial_mesh is that mesh on rank 0, empty elsewhere,
   // whose element order the ParMesh of the run must keep, rank by rank.
   ITimeSolver(const std::filesystem::path &input_results_dir, mfem::Mesh &&input_serial_mesh,
               int input_save_interval)
      : results_dir(input_results_dir),
        serial_mesh(std::move(input_serial_mesh)),
        save_interval(input_save_interval)
   {
      MFEM_VERIFY(save_interval >= 1, "output.gf_interval must be at least 1.");
   }

   // Gathers the fields of a step onto serial_mesh and saves them on rank 0
   // as <results>/<name>_XXXX.gf; every rank takes part.
   void save_fields(int step,
                    std::initializer_list<std::pair<const char *, const mfem::ParGridFunction *>> fields)
   {
      for (const auto &[name, field] : fields)
      {
         const mfem::GridFunction serial_field = field->GetSerialGridFunction(0, serial_mesh);
         if (mfem::Mpi::Root())
            SystemTools::save_gf(results_dir, name, step, serial_field);
      }
   }

   // Whether the fields of step, of num_steps, are saved: step 0, every
   // save_interval-th step and the last.
   bool is_saved(int step, int num_steps) const
   {
      return SystemTools::is_saved_step(step, num_steps, save_interval);
   }

   // Prints the Newton iterations of a converged step and its wall-clock
   // time since step_timer was restarted.
   static void print_converged(int iterations, mfem::StopWatch &step_timer)
   {
      mfem::out << "converged in " << iterations
                << " iterations. Time taken: " << std::fixed << std::setprecision(2)
                << step_timer.RealTime() << " sec. " << SystemTools::get_time()
                << std::defaultfloat << std::setprecision(6) << '\n';
   }

   // <results>/time.csv on rank 0, with its header and step 0; not open
   // elsewhere.
   std::ofstream open_time_file() const
   {
      std::ofstream time_file;
      if (mfem::Mpi::Root())
      {
         time_file.open(results_dir / "time.csv");
         time_file << "step,time,dt,iterations\n" << std::scientific << std::setprecision(16)
                   << 0 << ',' << 0.0 << ',' << 0.0 << ',' << 0 << '\n';
      }
      return time_file;
   }

   // <results>/time.csv on rank 0 for a run restarted from last_step: its
   // header and rows up to last_step are kept, the later ones dropped, and
   // the next rows appended; not open elsewhere.
   std::ofstream reopen_time_file(int last_step) const
   {
      std::ofstream time_file;
      if (mfem::Mpi::Root())
      {
         std::vector<std::string> kept;
         std::ifstream old_file(results_dir / "time.csv");
         MFEM_VERIFY(old_file, "No " << (results_dir / "time.csv") << " to restart from.");
         std::string line;
         while (std::getline(old_file, line))
         {
            if (kept.empty())
            {
               kept.push_back(line);
               continue;
            }
            std::istringstream row(line);
            int step = -1;
            row >> step;
            if (row && step <= last_step)
               kept.push_back(line);
         }
         old_file.close();
         time_file.open(results_dir / "time.csv");
         for (const std::string &row : kept)
            time_file << row << '\n';
         time_file << std::scientific << std::setprecision(16) << std::flush;
      }
      return time_file;
   }

   // One row of time.csv, written on rank 0 and flushed, so that the file
   // lists the steps saved so far should the run be stopped.
   static void write_time(std::ofstream &time_file, int step, double time, double dt,
                          int iterations)
   {
      if (mfem::Mpi::Root())
         time_file << step << ',' << time << ',' << dt << ',' << iterations << '\n'
                   << std::flush;
   }

   const std::filesystem::path results_dir;   // folder of the results
   mfem::Mesh serial_mesh;                    // all elements on rank 0, empty elsewhere
   const int save_interval;                   // the fields of every save_interval-th step are saved
};

#endif
