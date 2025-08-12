#include <iostream>
#include <vector>
#include <Eigen/Dense>
#include <chrono>

using namespace std;
using namespace Eigen;

//Defining parameters

const int m = 11;
const double k = 0.001;
const double h = 0.1;
const double r = k/(2*h*h);
const double s_val= k/(4*h);
const int K=static_cast<int>(3600/k);

//Defining initial conditions
double phi_0(double x){
    if (x<=0.5) return x;
    else return 1.0-x;
}

int main(){
    MatrixXd A=MatrixXd::Zero(m,m);
    MatrixXd B=MatrixXd::Zero(m,m);
    MatrixXd phi=MatrixXd::Zero(m,K+2);

    //Filling A and B
    for (int i=0; i<m;++i){
        for (int j =0; j<m;++j){
            if(i==j){
                A(i,j)=1+2*r;
                B(i,j)=1-2*r;
            }
            else if (i==j-1){
                A(i,j)=-r-s_val;
                B(i,j)=r+s_val;
            }
            else if (i==j+1){
                A(i,j) = -r+s_val;
                B(i,j)=r-s_val;
            }
        }

    }

    //Setting initial conditions
    for (int i = 1; i<m-1; ++i){
        phi(i,0)=phi_0(i*h);
    }

    //Direct Inverse Solver
    auto start_direct=chrono::high_resolution_clock::now();

    for (int j=1; j<=K; ++j){
        VectorXd rhs = B.block(1,1,m-2,m-2)*phi.block(1, j-1,m-2,1);
        phi.block(1,j,m-2,1)=A.block(1,1,m-2,m-2).inverse()*rhs;
    }
    auto end_direct=chrono::high_resolution_clock::now();
    chrono::duration<double>duration_direct=end_direct-start_direct;

    cout<<"Time Direct"<<duration_direct.count()<<" seconds"<<endl;
    cout<<"Final phi(direct):\n"<<phi.col(K).transpose()<<endl;

    //Thomas Algorithm

    VectorXd a(m-3),b(m-2),c(m-3),alpha(m-2),s(m-2);

    auto start_thomas = chrono::high_resolution_clock::now();

    for (int j =1;j<=K; ++j){
        //Extract diagonals
        for (int i = 0; i<m-2;++i){
            b(i) =A(i+1,i+1);
            if(i<m-3){
                a(i)=A(i+2,i+1); //lower diagonal
                c(i)=A(i+1,i+2); //upper diagonal
            }
        }

        VectorXd d = B.block(1,1,m-2,m-2)*phi.block(1,j-1,m-2,1);

        //Forward sweep
        alpha(0)=b(0);
        s(0)=d(0);
        for (int i=1; i<m-2;++i){
            alpha(i)=b(i)-a(i-1)*c(i-1)/alpha(i-1);
            s(i)=d(i)-a(i-1)*s(i-1)/alpha(i-1);
        }
        //Backward substitution
        phi(m-2,j)=s(m-3)/alpha(m-3);
        for (int i = m-4; i>=0;--i){
            phi(i+1,j)=(s(i)-c(i)*phi(i+2,j))/alpha(i);
        }
    }
    auto end_thomas = chrono::high_resolution_clock::now();
    chrono::duration<double>duration_thomas =end_thomas-start_thomas;

    cout<<"Time_Thomas: " <<duration_thomas.count()<<" second"<<endl;
    cout<<"Final phi (Thomas):\n" <<phi.col(K).transpose()<<endl;

    return 0;

}
