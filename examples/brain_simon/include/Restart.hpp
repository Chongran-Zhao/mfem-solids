// ============================================================================
// Restart.hpp
//
// The restart of brain_simon from a saved step, of driver_TaylorHood_dynamic
// and test_preconditioner: the state of the step, disp_XXXX.gf, velo_XXXX.gf,
// acce_XXXX.gf and pres_XXXX.gf of the results folder, lives on its
// mesh.mesh, the serial mesh of the first run in the element order of its
// ranks. The run restarted reads that mesh and splits it among its ranks in
// contiguous blocks of elements, so that ParMesh::GetSerialMesh keeps its
// element order and the fields of the later steps are saved on it too.
//
// Author: Chongran Zhao
// Date: Dec. 2, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#ifndef RESTART_HPP
#define RESTART_HPP

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include <mfem.hpp>

// The mesh of a results folder, <results_dir>/mesh.mesh, with the parts of
// mesh_file, the element attribute sets, which it lacks.
inline mfem::Mesh read_restart_mesh(const std::filesystem::path &results_dir,
                                    const mfem::Mesh &mesh_file)
{
   const std::filesystem::path path = results_dir / "mesh.mesh";
   MFEM_VERIFY(std::filesystem::exists(path), "No " << path << " to restart from.");
   mfem::Mesh mesh(path.string());
   MFEM_VERIFY(mesh.GetNE() == mesh_file.GetNE(),
               path << " has " << mesh.GetNE() << " elements, the mesh file "
               << mesh_file.GetNE() << ".");
   mesh_file.attribute_sets.Copy(mesh.attribute_sets);
   return mesh;
}

// The rank of each element of num_elements for num_ranks ranks, in
// contiguous blocks, nondecreasing with the element.
inline std::vector<int> contiguous_partitioning(int num_elements, int num_ranks)
{
   std::vector<int> partitioning(num_elements);
   for (int elem = 0; elem < num_elements; elem++)
      partitioning[elem] = static_cast<int>(static_cast<long long>(elem) * num_ranks / num_elements);
   return partitioning;
}

// Sets field, on the ParMesh split from serial_mesh by partitioning, to
// <results_dir>/<name>_XXXX.gf of step, saved on serial_mesh.
inline void read_restart_field(const std::filesystem::path &results_dir, const std::string &name,
                               int step, mfem::Mesh &serial_mesh,
                               const std::vector<int> &partitioning, mfem::ParGridFunction &field)
{
   std::ostringstream file_name;
   file_name << name << '_' << std::setw(4) << std::setfill('0') << step << ".gf";
   const std::filesystem::path path = results_dir / file_name.str();
   std::ifstream gf_file(path);
   MFEM_VERIFY(gf_file, "No " << path << " to restart from.");
   mfem::GridFunction serial_field(&serial_mesh, gf_file);
   mfem::ParGridFunction local_field(field.ParFESpace()->GetParMesh(), &serial_field,
                                     partitioning.data());
   MFEM_VERIFY(local_field.Size() == field.Size(), path << " does not match the space of " << name << ".");
   field = local_field;
}

#endif
