// SPDX-License-Identifier: GPL-3.0-only
// Derived from PRIMAL SparseSVM_api, upstream commit e6de894b0ae08f5ceeb7ebd94eb6fc6747bccc43.
// Original authors: Zichong Li, Qianli Shen and Tuo Zhao (upstream DESCRIPTION).
// Changes 2026-10-31: weighted loss coefficients and input mapping; engine unchanged.
// See LICENSE in this directory for the GNU General Public License version 3.
// Weighted sparse-SVM adapter for the upstream, unchanged PRIMAL PSM engine.
// Same LP as SparseSVM_api, with sample loss coefficients in place of ones.
// Map the input and fill signed blocks directly, avoiding two dense n*d copies.
#include "PSM/PSM.hpp"
extern "C" void WeightedSparseSVM_api(int *np, int *dp, double *xp, double *yp,
 double *weights, int *max_it, double *threshold, int *T, double *radii,
 double *coef, double *loss, double *bias) {
 const int n=*np,d=*dp;
 Eigen::Map<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> X(xp,n,d);
 Eigen::Map<Eigen::VectorXd> y(yp,n);
 Eigen::Map<Eigen::VectorXd> a(weights,n);
 Eigen::MatrixXd A(n+1,2*n+2*d+3);
 Eigen::VectorXd b=Eigen::VectorXd::Ones(n+1);
 Eigen::VectorXd bb=Eigen::VectorXd::Zero(n+1);
 Eigen::VectorXd c=Eigen::VectorXd::Zero(2*n+2*d+3);
 Eigen::VectorXd cb=Eigen::VectorXd::Zero(2*n+2*d+3);
 A.setZero(); A.block(0,0,1,2*d).setOnes();
 for(int j=0;j<d;++j){
  A.block(1,j,n,1)=y.array()*X.col(j).array();
  A.block(1,d+j,n,1)=-A.block(1,j,n,1);
 }
 A.block(1,2*d,n,1)=y; A.block(1,2*d+1,n,1)=-y;
 A.block(1,2*d+2,n,n)=-Eigen::MatrixXd::Identity(n,n);
 A.block(0,2*d+n+2,n+1,n+1).setIdentity();
 b(0)=0; bb(0)=1; c.tail(n)=-a;
 PSM psm(A,b,bb,c,cb);
 PSMresult result=psm.solve(*max_it,*threshold);
 *T=result.T;
 for(int t=0;t<*T;++t){
  radii[t]=result.lambda_list[t]; loss[t]=-result.y_list[t];
  for(int j=0;j<d;++j)coef[t*d+j]=result.x_list(j,t)-result.x_list(j+d,t);
  bias[t]=result.x_list(2*d,t)-result.x_list(2*d+1,t);
 }
}
