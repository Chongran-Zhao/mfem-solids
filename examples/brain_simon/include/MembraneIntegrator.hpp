// ============================================================================
// MembraneIntegrator.hpp
//
// The falx and the tentorium of SIMon, a membrane on the inner faces
// "falx_tentorium" of the mesh, the boundary elements under the shells of
// part FALX-TENT of Simon.k (*SECTION_SHELL ELFORM = 5, a membrane, of
// thickness T1 = 1.27 mm; *MAT_ELASTIC E = 31.5 MPa, nu = 0.45,
// rho = 1.13e-9 ton/mm^3). The membrane shares the nodes of the faces of the
// solids under it and has no bending stiffness.
//
// Its material is St. Venant-Kirchhoff in plane stress, the elastic
// material of the shell with large rotations: on the reference face, with an
// orthonormal basis e_1, e_2 of its tangent plane, the surface deformation
// gradient F = dx / dX of 3 x 2, its Green-Lagrange strain
// E = (F^T F - I) / 2 of 2 x 2, and
//    S = lambda_s tr(E) I + 2 mu E,   lambda_s = E nu / (1 - nu^2),
//    mu = E / (2 (1 + nu)),
//    W = thickness int ( lambda_s tr(E)^2 / 2 + mu E : E ) dA.
// In the Voigt form [E_11, E_22, 2 E_12] of the strain, with B_ai the strain
// of the displacement of the dof a along x_i,
//    B_ai = [ N_a,1 F_i1,  N_a,2 F_i2,  N_a,1 F_i2 + N_a,2 F_i1 ],
// the internal force and the tangent are
//    f_ai    = thickness int B_ai . S dA,
//    K_ai,bj = thickness int ( B_ai . D B_bj + delta_ij grad N_a . S grad N_b ) dA,
//    D = [ lambda_s + 2 mu, lambda_s, 0;  lambda_s, lambda_s + 2 mu, 0;  0, 0, mu ].
// The integrator works on the boundary elements of an mfem::ParNonlinearForm
// of the displacement space; the element dofs are ordered by component.
//
// Author: Chongran Zhao
// Date: Dec. 4, 2026
// Email: chongran_zhao@brown.edu
// ============================================================================
#ifndef MEMBRANE_INTEGRATOR_HPP
#define MEMBRANE_INTEGRATOR_HPP

#include <cmath>

#include <mfem.hpp>

class MembraneIntegrator : public mfem::NonlinearFormIntegrator
{
public:
   // A membrane of Young's modulus youngs, Poisson's ratio poisson and
   // thickness thickness, integrated by the Gauss rule of order quad_order.
   MembraneIntegrator(double youngs, double poisson, double input_thickness, int input_quad_order)
      : lambda_s(youngs * poisson / (1.0 - poisson * poisson)),
        mu(youngs / (2.0 * (1.0 + poisson))),
        thickness(input_thickness),
        quad_order(input_quad_order)
   {
   }

   // Required by MFEM: the elastic energy of the membrane on a boundary
   // element.
   mfem::real_t GetElementEnergy(const mfem::FiniteElement &elem,
                                 mfem::ElementTransformation &elem_map,
                                 const mfem::Vector &elem_disp) override
   {
      double energy = 0.0;
      const mfem::IntegrationRule &rule = get_rule(elem);
      for (int qq = 0; qq < rule.GetNPoints(); qq++)
      {
         const double weight = set_point(elem, elem_map, elem_disp, rule.IntPoint(qq));
         const double trace = strain(0) + strain(1);
         energy += weight * (0.5 * lambda_s * trace * trace
                             + mu * (strain(0) * strain(0) + strain(1) * strain(1)
                                     + 0.5 * strain(2) * strain(2)));
      }
      return energy;
   }

   // Required by MFEM: the internal force f_ai of a boundary element.
   void AssembleElementVector(const mfem::FiniteElement &elem, mfem::ElementTransformation &elem_map,
                              const mfem::Vector &elem_disp, mfem::Vector &force) override
   {
      const int num_dofs = elem.GetDof();
      force.SetSize(3 * num_dofs);
      force = 0.0;
      const mfem::IntegrationRule &rule = get_rule(elem);
      for (int qq = 0; qq < rule.GetNPoints(); qq++)
      {
         const double weight = set_point(elem, elem_map, elem_disp, rule.IntPoint(qq));
         for (int ii = 0; ii < 3; ii++)
            for (int aa = 0; aa < num_dofs; aa++)
            {
               set_strain_of_dof(aa, ii, strain_a);
               force(aa + ii * num_dofs) += weight * (strain_a * stress);
            }
      }
   }

   // Required by MFEM: the tangent K_ai,bj of a boundary element.
   void AssembleElementGrad(const mfem::FiniteElement &elem, mfem::ElementTransformation &elem_map,
                            const mfem::Vector &elem_disp, mfem::DenseMatrix &tangent) override
   {
      const int num_dofs = elem.GetDof();
      tangent.SetSize(3 * num_dofs);
      tangent = 0.0;
      const mfem::IntegrationRule &rule = get_rule(elem);
      for (int qq = 0; qq < rule.GetNPoints(); qq++)
      {
         const double weight = set_point(elem, elem_map, elem_disp, rule.IntPoint(qq));
         for (int ii = 0; ii < 3; ii++)
            for (int aa = 0; aa < num_dofs; aa++)
            {
               set_strain_of_dof(aa, ii, strain_a);
               // D B_ai
               stress_a(0) = (lambda_s + 2.0 * mu) * strain_a(0) + lambda_s * strain_a(1);
               stress_a(1) = lambda_s * strain_a(0) + (lambda_s + 2.0 * mu) * strain_a(1);
               stress_a(2) = mu * strain_a(2);
               for (int jj = 0; jj < 3; jj++)
                  for (int bb = 0; bb < num_dofs; bb++)
                  {
                     set_strain_of_dof(bb, jj, strain_b);
                     double value = strain_b * stress_a;
                     if (ii == jj)
                        value += grad_shape(aa, 0) * (stress(0) * grad_shape(bb, 0) + stress(2) * grad_shape(bb, 1))
                                 + grad_shape(aa, 1) * (stress(2) * grad_shape(bb, 0) + stress(1) * grad_shape(bb, 1));
                     tangent(aa + ii * num_dofs, bb + jj * num_dofs) += weight * value;
                  }
            }
      }
   }

private:
   const mfem::IntegrationRule &get_rule(const mfem::FiniteElement &elem) const
   {
      return mfem::IntRules.Get(elem.GetGeomType(), quad_order);
   }

   // At the point point of the boundary element: the gradients of the shape
   // functions on the orthonormal basis of the reference face, grad_shape,
   // the surface deformation gradient, def_grad, of 3 x 2, the strain
   // [E_11, E_22, 2 E_12] and the stress [S_11, S_22, S_12]. Returns
   // thickness times the weight of the point on the reference face.
   double set_point(const mfem::FiniteElement &elem, mfem::ElementTransformation &elem_map,
                    const mfem::Vector &elem_disp, const mfem::IntegrationPoint &point)
   {
      const int num_dofs = elem.GetDof();
      elem_map.SetIntPoint(&point);
      ref_shape.SetSize(num_dofs, 2);
      grad_shape.SetSize(num_dofs, 2);
      elem.CalcDShape(point, ref_shape);

      // The orthonormal basis e_1 = G_1 / |G_1|, e_2 of the tangent plane,
      // from the columns G_1, G_2 of the reference Jacobian, and that
      // Jacobian on it, jac_local = [e_1 e_2]^T [G_1 G_2], of 2 x 2.
      const mfem::DenseMatrix &jac = elem_map.Jacobian();
      mfem::Vector tangent_1(3), tangent_2(3), basis_1(3), basis_2(3);
      jac.GetColumn(0, tangent_1);
      jac.GetColumn(1, tangent_2);
      basis_1 = tangent_1;
      basis_1 /= basis_1.Norml2();
      basis_2 = tangent_2;
      basis_2.Add(-(basis_1 * tangent_2), basis_1);
      basis_2 /= basis_2.Norml2();
      jac_local(0, 0) = basis_1 * tangent_1;
      jac_local(0, 1) = basis_1 * tangent_2;
      jac_local(1, 0) = 0.0;
      jac_local(1, 1) = basis_2 * tangent_2;
      mfem::CalcInverse(jac_local, jac_local_inv);
      mfem::Mult(ref_shape, jac_local_inv, grad_shape);

      // F = [e_1 e_2] + sum_a u_a grad N_a^T.
      const mfem::DenseMatrix disp(const_cast<double *>(elem_disp.GetData()), num_dofs, 3);
      mfem::MultAtB(disp, grad_shape, def_grad);
      for (int ii = 0; ii < 3; ii++)
      {
         def_grad(ii, 0) += basis_1(ii);
         def_grad(ii, 1) += basis_2(ii);
      }

      double metric_11 = 0.0, metric_22 = 0.0, metric_12 = 0.0;
      for (int ii = 0; ii < 3; ii++)
      {
         metric_11 += def_grad(ii, 0) * def_grad(ii, 0);
         metric_22 += def_grad(ii, 1) * def_grad(ii, 1);
         metric_12 += def_grad(ii, 0) * def_grad(ii, 1);
      }
      strain(0) = 0.5 * (metric_11 - 1.0);
      strain(1) = 0.5 * (metric_22 - 1.0);
      strain(2) = metric_12;
      const double trace = strain(0) + strain(1);
      stress(0) = lambda_s * trace + 2.0 * mu * strain(0);
      stress(1) = lambda_s * trace + 2.0 * mu * strain(1);
      stress(2) = mu * strain(2);

      return thickness * point.weight * elem_map.Weight();
   }

   // B_ai, the strain of a unit displacement of dof aa along x_ii.
   void set_strain_of_dof(int aa, int ii, mfem::Vector &strain_dof) const
   {
      strain_dof(0) = grad_shape(aa, 0) * def_grad(ii, 0);
      strain_dof(1) = grad_shape(aa, 1) * def_grad(ii, 1);
      strain_dof(2) = grad_shape(aa, 0) * def_grad(ii, 1) + grad_shape(aa, 1) * def_grad(ii, 0);
   }

   const double lambda_s;                                                 // E nu / (1 - nu^2), of plane stress
   const double mu;                                                       // shear modulus
   const double thickness;                                                // of the membrane
   const int quad_order;                                                  // of the Gauss rule on the faces

   // Work space of a point.
   mfem::DenseMatrix ref_shape;                                           // dN_a / dxi, of the reference face
   mfem::DenseMatrix grad_shape;                                          // dN_a / dX on [e_1 e_2]
   mfem::DenseMatrix jac_local = mfem::DenseMatrix(2);                    // [e_1 e_2]^T dX / dxi
   mfem::DenseMatrix jac_local_inv = mfem::DenseMatrix(2);                // its inverse
   mfem::DenseMatrix def_grad = mfem::DenseMatrix(3, 2);                  // F
   mfem::Vector strain = mfem::Vector(3);                                 // [E_11, E_22, 2 E_12]
   mfem::Vector stress = mfem::Vector(3);                                 // [S_11, S_22, S_12]
   mfem::Vector strain_a = mfem::Vector(3), strain_b = mfem::Vector(3);   // B_ai, B_bj
   mfem::Vector stress_a = mfem::Vector(3);                               // D B_ai
};

#endif
