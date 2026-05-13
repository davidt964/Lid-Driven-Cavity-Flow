%==========================================================================
% AUTHOR: David L. Tran
%
% Lid-Driven Cavity Flow
%
%==========================================================================

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                          %
%                       Clear Cache                        %
%                                                          %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc; close all; clearvars;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                          %
%                        Variables                         %
%                                                          %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

global nu nv nx ny nq np iu iv ip dx dy dt u_right u_left u_top u_bottom v_right v_left v_top v_bottom  u_x u_y v_x v_y p_x p_y t_max t_arr

%need to set up the stacked vector q:
% q = [ | ]
%     [ u ]
%     [ | ]
%     [ | ]
%     [ v ]
%     [ | ].
% UNSTACK U AND V

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                          %
%                           Loops                          %
%                                                          %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

setup(); %this function already calls the define_BC function
% draw_stagg();

[q, p, A] = define_IC();
qold = q;
pold = p;
Aold = A;

%need to store the BC_lap from n = 1 to compute n = 2
Lqbc_old = BC_lap();
resid = zeros(length(t_arr)-1,1);

for n = 2:length(t_arr)
   %compute A starting at n
   Anew = adv(q);
   
   %compute Lqbc starting at n+1
   Lqbc = BC_lap();

   %compute step 1: intermediate momentum equation
   step = 1;
   rhs_1_mom = Stimes(q) - (dt / 2) * (3 * Anew - Aold) + (dt * nu/2) * (Lqbc + Lqbc_old);

   %solve for qF using CG(eq1 is of form: Ax = b where A = R and x = q^F).
   qF = CG_solv(q, rhs_1_mom, step);
  
   %compute step 2: pressure Poisson equation
   step = 2;

   %only Dpbc is needed for n+1
   Dpbc = BC_div();
   
   rhs_2_press = (1 / dt) * (div(qF) + Dpbc);

   %solve for pressure using CG solver
   p = CG_solv(pold, rhs_2_press, step);
   pold = p;

   %store old Lqbc
   Lqbc_old = Lqbc;

   %store old A as current A
   Aold = Anew;

   %compute updated q using projection method
   q = qF - dt * R_inv(grad(p));

   %compute 2-norm of residual
   resid_rms(n-1,1) = rms(abs(q - qold));

   qold = q;

%     fprintf('Timestep: %d, 2NORM: %e\n', n, resid(n-1,1));
end


%draw results
draw_results(q, p, resid_rms);



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                          %
%                         Function                         %
%                                                          %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function setup
%performs initialization of many variables and setup
global nu nv nx ny nq np iu iv ip dx dy dt u_right u_left u_top u_bottom v_right v_left v_top v_bottom  u_x u_y v_x v_y p_x p_y t_max t_arr Lx Ly

nx = 50;   %number of cells in x direction
ny = 50;   %number of cells in y direction

Lx = 1;     %length of domain in x direction
Ly = 1;     %length of domain in y direction

dx = Lx / nx;   %grid sizing in x direction
dy = Ly / ny;   %grid sizing in y direction

%sizes of respective vectors
np = nx*ny - 1; %number of p points
num_u = (nx-1)*ny; %number of u points
num_v = (ny-1)*nx; %number of v points
nq = num_u + num_v; %number of q points, which is vector stack of u and v

%call the function to define the boundary conditions (BCs)
define_BC();

%Time-stepping
CFL = 0.35;              %Courant number
dt = CFL * dx / u_top;  %time-step size based on dx and u_top
t_start = 0;            %start time in [s]
t_max = 20.0;            %maximum time in [s]
t_arr = t_start:dt:t_max;

%pointers
%cheat and make the vectors a bit larger rather than - 1 term for some.
%also preallocate array size to this!
iu = zeros(nx,ny);
iv = zeros(nx,ny);
ip = zeros(nx,ny);

%coordinates of all cell corners
x_corner = 0:dx:Lx;
y_corner = 0:dy:Ly;

%coordinates and meshgrid of u cell faces
% x_face_u = dx:dx:Lx-dx;
x_face_u = 0:dx:Lx;
y_face_u = dy/2:dy:Ly-dy/2;
[u_x, u_y] = meshgrid(x_face_u, y_face_u);
u_x = u_x';
u_y = u_y';

%coordinates and meshgrid of v cell faces
x_face_v = dx/2:dx:Lx-dx/2;
y_face_v = 0:dy:Ly;
[v_x, v_y] = meshgrid(x_face_v, y_face_v);
v_x = v_x';
v_y = v_y';

%coordinates and meshgrid of p cell centers
x_center = dx/2:dx:Lx-dx/2;
y_center = dy/2:dy:Ly-dy/2;
[p_x, p_y] = meshgrid(x_center, y_center);
p_x = p_x';
p_y = p_y';

%==== pointer from u,v to q ====
%for the u-velocity
%refer to chart made in class (these are unknowns)

next = 0;
for i = 2:nx
   for j = 1:ny
      next = next + 1;
      iu(i,j) = next; %issue with this is that it dynamically changes the size of the array, adding comp time
  end
end

if next ~= num_u
  error('nu is wrong size! Check iu');
end

%for the v-velocity
for i = 1:nx
   for j = 2:ny
      %note we do NOT reset 'next'
      next = next + 1;
      iv(i,j) = next;
  end
end

%perform a coding check (set nx ~= ny to ensure values add up and loops are
%correct)
if next ~= nq
  error('nv is wrong size! Check iv');
end

%==== pointer from p array to p ====
%for the pressure
%refer to chart made in class (these are unknowns)
next = 0;
for j = 1:ny
  for i = 1:nx
      if i == 1 && j == 1
          %pinned pressure value
      else
         next = next + 1;
         ip(i,j) = next;
      end
    
  end
end

if next ~= np
  error('np is wrong size! Check ip');
end

end

%=====================================================
function draw_stagg()
%draw the staggered grid
global u_x u_y v_x v_y p_x p_y

figure;
hold on;
grid on;
plot(u_x(:,1), u_y(:,1),'g>');
plot(u_x(:,end), u_y(:,end),'g>');
plot(u_x(:,2:end-1), u_y(:,2:end-1), 'b>');
plot(v_x, v_y,'b^');
plot(v_x(1,1:end), v_y(1,1:end),'r^');
plot(v_x(end,1:end), v_y(end,1:end),'r^');
plot(p_x, p_y,'ro');
scatter(p_x(1,1), p_y(1,1),'ro', 'filled');
set(gcf,'Position',[0 25 1200 600]);
xlabel('$x$ (m)','FontSize', 16, 'Interpreter','latex');
ylabel('$y$ (m)','FontSize', 16, 'Interpreter','latex');
title('Staggered Grid (pinned pressure point and boundaries included)','Interpreter','latex');
set(gca,'LineWidth',1.5,'FontSize',16);

end

%=====================================================
function xq = grad(xp)
  %gradient function
  %input: xp is of size np
  %output: xq is of size nq
  %gradient in the u direction
  %split the for loops instead of if statement
  global nx ny nq iu iv ip dx dy

  xq = zeros(nq,1);

  %bottom row
  j = 1;
  i = 2;
  xq(iu(i,j)) = (xp(ip(i,j))             ) / dx;

  %removed pinned value of -xp(ip(i-1,j))
      for i = 3:nx
          xq(iu(i,j)) = (xp(ip(i,j)) - xp(ip(i-1,j))) / dx;
      end

  %all the other interior nodes
  for j = 2:ny
      for i = 2:nx
          xq(iu(i,j)) = (xp(ip(i,j)) - xp(ip(i-1,j))) / dx;
      end
  end

  %need to code the v component of gradient
  j = 2;
  i = 1;
  xq(iv(i,j)) = (xp(ip(i,j))             ) / dy;

  %remove pinned value of -xp(ip(i,j-1))
  for j = 3:ny
       xq(iv(i,j)) = (xp(ip(i,j)) - xp(ip(i,j-1))) / dy;
  end

  %all the other interior nodes
  for i = 2:nx
%       xq(iv(i,j)) = (xp(ip(i,j)) - xp(ip(i,j-1))) / dy;
      for j = 2:ny
           xq(iv(i,j)) = (xp(ip(i,j)) - xp(ip(i,j-1))) / dy;
      end
  end

end

%=====================================================
function xp = div(xq)
  %input: xq is of size nq
  %output: xp is of size np
  global nx ny np iu iv ip dx dy

  xp = zeros(np,1);
%     %if we have NO PINNING OR BCs
%     for j = 1:ny
%         for i = 1:nx
%             xp(ip(i,j)) = (xq(iu(i+1,j)) - xq(iu(i,j))) / dx ...
%                         + (xq(iv(i,j+1)) - xq(iv(i,j))) / dy;
%           
%         end
%     end
  %bottom row
  j = 1;
      for i = 2:nx-1
          xp(ip(i,j)) = (xq(iu(i+1,j)) - xq(iu(i,j))) / dx ...
                      + (xq(iv(i,j+1))              ) / dy;    %- xq(iv(i,j)) = -v_bottom/dy
        
      end

  %bottom right corner
  i = nx;
  xp(ip(i,j)) = (                 - xq(iu(i,j))) / dx ...  % xq(iu(i+1,j))/dx = u_right/dx
              + (xq(iv(i,j+1))                 ) / dy;     % - xq(iv(i,j))/dy = - v_bottom/dy

  %top row
  j = ny;

       %top left corner
      i = 1;
      xp(ip(i,j)) = (xq(iu(i+1,j))              ) / dx ... %-xq(iu(i,j)) = -u_left/dx
                  + (              - xq(iv(i,j))) / dy; %xq(iv(i,j+1)) = v_top/dy
      
      %top interior
      for i = 2:nx-1
          xp(ip(i,j)) = (xq(iu(i+1,j)) - xq(iu(i,j))) / dx ...
                      + (              - xq(iv(i,j))) / dy; %xq(iv(i,j+1)) = v_top/dy
      end

      %top right corner
      i = nx;
      xp(ip(i,j)) = (              - xq(iu(i,j))) / dx ... %xq(iu(i+1,j)) = u_right/dx
                  + (              - xq(iv(i,j))) / dy; %xq(iv(i,j+1)) = v_top/dy

  %interior cells
  for j = 2:ny-1
      for i = 2:nx-1
          xp(ip(i,j)) = (xq(iu(i+1,j)) - xq(iu(i,j))) / dx ...
                      + (xq(iv(i,j+1)) - xq(iv(i,j))) / dy;       
      end
  end

  %left row
  i = 1;
  for j = 2:ny-1
       xp(ip(i,j)) = (xq(iu(i+1,j))              ) / dx ... % - xq(iu(i,j)) = -u_left/dx
                   + (xq(iv(i,j+1)) - xq(iv(i,j))) / dy;
  end

  %right row
  i = nx;
  for j = 2:ny-1
      xp(ip(i,j)) = (              - xq(iu(i,j))) / dx ... % xq(iu(i+1,j)) = u_right/dx
                  + (xq(iv(i,j+1)) - xq(iv(i,j))) / dy;
  end

end

%=====================================================
function BC_xp = BC_div( )
  %output: xp is of size np
  global u_left u_right v_top v_bottom dx dy ip nx ny np

  BC_xp = zeros(np,1);

  %bottom row
  j = 1;
      for i = 2:nx-1
          BC_xp(ip(i,j)) = -v_bottom/dy;
       
      end

  %bottom right corner
  i = nx;
  BC_xp(ip(i,j)) = u_right/dx - v_bottom/dy;

  %top row
  j = ny; 

      %top left corner
      i = 1;
      BC_xp(ip(i,j)) = -u_left/dx + v_top/dy;

      %top interior
      for i = 2:nx-1
          BC_xp(ip(i,j)) = v_top/dy;
      end

      %top right corner
      i = nx;
      BC_xp(ip(i,j)) = u_right/dx + v_top/dy;

      %need to deal with left and right BCs

   %left row
   i = 1;
   for j = 2:ny-1
       BC_xp(ip(i,j)) = -u_left / dx;
   end

   %right row
   i = nx;
   for j = 2:ny-1
       BC_xp(ip(i,j)) = u_right / dx;
   end
     
end

%=====================================================
function Lq = lap(xq)
%output: vector of size xp

global nx ny nq iu iv dx dy

Lq = zeros(nq,1);

%X DIRECTION interior
for j = 2:ny-1
   for i = 3:nx-1
       Lq(iu(i,j)) = (xq(iu(i+1,j)) - 2*xq(iu(i,j)) + xq(iu(i-1,j))) / dx^2 ...
                    +(xq(iu(i,j+1)) - 2*xq(iu(i,j)) + xq(iu(i,j-1))) / dy^2;
   end
end

%left row
i = 2;
for j = 2:ny-1
   Lq(iu(i,j)) = (xq(iu(i+1,j)) - 2*xq(iu(i,j))                ) / dx^2 ... %+ xq(iu(i-1,j)) / dx^2  = u_left / dx^2
                +(xq(iu(i,j+1)) - 2*xq(iu(i,j)) + xq(iu(i,j-1))) / dy^2;
end

%right row
i = nx;
for j = 2:ny-1
   Lq(iu(i,j)) = (              - 2*xq(iu(i,j)) + xq(iu(i-1,j))) / dx^2 ... %+ xq(iu(i+1,j)) / dx^2
                +(xq(iu(i,j+1)) - 2*xq(iu(i,j)) + xq(iu(i,j-1))) / dy^2;
end

%bottom row (skip pinned pressure value)
j = 1;
for i = 3:nx-1
   Lq(iu(i,j)) = (xq(iu(i+1,j)) - 2*xq(iu(i,j)) + xq(iu(i-1,j))) / dx^2 ...
                +(xq(iu(i,j+1)) - 3*xq(iu(i,j))                ) / dy^2; %xq(iu(i,j-1)) / dy^2
end

%top row
j = ny;
for i = 3:nx-1
   Lq(iu(i,j)) = (xq(iu(i+1,j)) - 2*xq(iu(i,j)) + xq(iu(i-1,j))) / dx^2 ...
                +(              - 3*xq(iu(i,j)) + xq(iu(i,j-1))) / dy^2; %xq(iu(i,j+1)) / dy^2
end

%left top corner
i = 2;
j = ny;
Lq(iu(i,j)) = (xq(iu(i+1,j)) - 2*xq(iu(i,j))                ) / dx^2 ... %xq(iu(i-1,j)) / dx^2
            +(              - 3*xq(iu(i,j)) + xq(iu(i,j-1))) / dy^2;%xq(iu(i,j+1)) / dy^2

%left bottom corner
i = 2;
j = 1;
Lq(iu(i,j)) = (xq(iu(i+1,j)) - 2*xq(iu(i,j))                ) / dx^2 ... %+xq(iu(i-1,j)) / dx^2
            +(xq(iu(i,j+1)) - 3*xq(iu(i,j))                ) / dy^2; %+ xq(iu(i,j-1)) / dy^2

%right top corner
i = nx;
j = ny;
Lq(iu(i,j)) = (             - 2*xq(iu(i,j)) + xq(iu(i-1,j))) / dx^2 ... %xq(iu(i+1,j)) / dx^2
            +(             - 3*xq(iu(i,j)) + xq(iu(i,j-1))) / dy^2; %xq(iu(i,j+1)) / dy^2

%right bottom corner
i = nx;
j = 1;
Lq(iu(i,j)) = (              - 2*xq(iu(i,j)) + xq(iu(i-1,j))) / dx^2 ... %xq(iu(i+1,j)) / dx^2
            +(xq(iu(i,j+1)) - 3*xq(iu(i,j))                ) / dy^2; %xq(iu(i,j-1)) / dy^2

%Y DIRECTION interior
for j = 3:ny-1
   for i = 2:nx-1
       Lq(iv(i,j)) = (xq(iv(i+1,j)) - 2*xq(iv(i,j)) + xq(iv(i-1,j))) / dx^2 ... %xq(iv(i+1,j))
                    +(xq(iv(i,j+1)) - 2*xq(iv(i,j)) + xq(iv(i,j-1))) / dy^2;
   end
end

%left row
i = 1;
for j = 3:ny-1
   Lq(iv(i,j)) = (xq(iv(i+1,j)) - 3*xq(iv(i,j))                ) / dx^2 ... %+ xq(iv(i-1,j)) / dx^2  = v_left / dx^2
                +(xq(iv(i,j+1)) - 2*xq(iv(i,j)) + xq(iv(i,j-1))) / dy^2;
end

%right row
i = nx;
for j = 3:ny-1
   Lq(iv(i,j)) = (              - 3*xq(iv(i,j)) + xq(iv(i-1,j))) / dx^2 ... %+ xq(iv(i+1,j)) / dx^2
                +(xq(iv(i,j+1)) - 2*xq(iv(i,j)) + xq(iv(i,j-1))) / dy^2;
end

%bottom row (skip pinned pressure value)
j = 2;
for i = 2:nx-1
   Lq(iv(i,j)) = (xq(iv(i+1,j)) - 2*xq(iv(i,j)) + xq(iv(i-1,j))) / dx^2 ...
                +(xq(iv(i,j+1)) - 2*xq(iv(i,j))                ) / dy^2; %xq(iv(i,j-1)) / dy^2
end

%top row
j = ny;
for i = 2:nx-1
   Lq(iv(i,j)) = (xq(iv(i+1,j)) - 2*xq(iv(i,j)) + xq(iv(i-1,j))) / dx^2 ...
                +(              - 2*xq(iv(i,j)) + xq(iv(i,j-1))) / dy^2; %xq(iv(i,j+1)) / dy^2
end

%left top corner
i = 1;
j = ny;
Lq(iv(i,j)) = (xq(iv(i+1,j)) - 3*xq(iv(i,j))                ) / dx^2 ... %xq(iv(i-1,j)) / dx^2
            +(              - 2*xq(iv(i,j)) + xq(iv(i,j-1))) / dy^2;%xq(iv(i,j+1)) / dy^2

%left bottom corner
i = 1;
j = 2;
Lq(iv(i,j)) = (xq(iv(i+1,j)) - 3*xq(iv(i,j))                ) / dx^2 ... %+xq(iv(i-1,j)) / dx^2
            +(xq(iv(i,j+1)) - 2*xq(iv(i,j))                ) / dy^2; %+ xq(iv(i,j-1)) / dy^2

%right top corner
i = nx;
j = ny;
Lq(iv(i,j)) = (             - 3*xq(iv(i,j)) + xq(iv(i-1,j))) / dx^2 ... %xq(iv(i+1,j)) / dx^2
            +(             - 2*xq(iv(i,j)) + xq(iv(i,j-1))) / dy^2; %xq(iv(i,j+1)) / dy^2

%right bottom corner
i = nx;
j = 2;
Lq(iv(i,j)) = (              - 3*xq(iv(i,j)) + xq(iv(i-1,j))) / dx^2 ... %xq(iv(i+1,j)) / dx^2
            +(xq(iv(i,j+1)) - 2*xq(iv(i,j))                ) / dy^2; %xq(iv(i,j-1)) / dy^2

end

%=====================================================
function BC_Lq = BC_lap()
%computes the boundary condition Laplacian vector

global u_left u_right u_top u_bottom v_left v_right v_top v_bottom dx dy iu iv ip nx ny np

BC_Lq = zeros(np,1);

%====u component=====
%left row
i = 2;
for j = 2:ny-1
   BC_Lq(iu(i,j)) = u_left / dx^2;
end

%left top corner
i = 2;
j = ny;
BC_Lq(iu(i,j)) = u_left / dx^2 + 2 * u_top / dy^2;

%top row
j = ny;
for i = 3:nx-1
   BC_Lq(iu(i,j)) = 2 * u_top / dy^2;
end

%right top corner
i = nx;
j = ny;
BC_Lq(iu(i,j)) = u_right / dx^2 + 2 * u_top / dy^2;

%right row
i = nx;
for j = 2:ny-1
   BC_Lq(iu(i,j)) = u_right / dx^2;
end

%right bottom corner
i = nx;
j = 1;
BC_Lq(iu(i,j)) = u_right / dx^2 + 2 * u_bottom / dy^2;

%bottom row (skip pinned pressure value)
j = 1;
for i = 3:nx-1
   BC_Lq(iu(i,j)) = 2 * u_bottom / dy^2;
end

%left bottom corner (pinned pressure value)
i = 2;
j = 1;
BC_Lq(iu(i,j)) = u_left / dx^2 + 2 * u_bottom / dy^2;

%====v component=====
%left bottom corner (pinned pressure value)
i = 1;
j = 2;
BC_Lq(iv(i,j)) = 2 * v_left / dx^2 + v_bottom / dy^2;

%left row
i = 1;
for j = 3:ny-1
   BC_Lq(iv(i,j)) =  2 * v_left / dx^2;
end

%left top corner
i = 1;
j = ny;
BC_Lq(iv(i,j)) = 2 * v_left/ dx^2 + v_top / dy^2;

%top row
j = ny;
for i = 2:nx-1
   BC_Lq(iv(i,j)) = v_top / dy^2;
end

%right top corner
i = nx;
j = ny;
BC_Lq(iv(i,j)) = 2 * v_right / dx^2 + v_top / dy^2;

%right row
i = nx;
for j = 3:ny-1
   BC_Lq(iv(i,j)) = 2 * v_right/ dx^2;
end

%right bottom corner
i = nx;
j = 2;
BC_Lq(iv(i,j)) = 2 * v_right / dx^2 + v_bottom / dy^2;

%bottom row (skip pinned pressure value)
j = 2;
for i = 2:nx-1
   BC_Lq(iv(i,j)) = v_bottom / dy^2;
end

end

%=====================================================
function Aq = adv(xq)
%computes the discrete nonlinear advection operator
%INPUT: xq vector of size nq x 1
%OUTPUT: Aq vector of size nq x 1

global nx ny nq iu iv dx dy u_right u_left u_top u_bottom v_right v_left v_top v_bottom

Aq = zeros(nq,1);

%====X DIRECTION====
%interior points
for i = 3:nx-1
   for j = 2:ny-1
       u_north = (xq(iu(i,j)) + xq(iu(i,j+1)));
       u_south = (xq(iu(i,j-1)) + xq(iu(i,j)));
       u_east = (xq(iu(i,j)) + xq(iu(i+1,j)));
       u_west = (xq(iu(i-1,j)) + xq(iu(i,j)));
       v_north = (xq(iv(i-1,j+1)) + xq(iv(i,j+1)));
       v_south = (xq(iv(i-1,j)) + xq(iv(i,j)));
       Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);
   end
end

%bottom left corner
i = 2;
j = 1;
u_north = (xq(iu(i,j)) + xq(iu(i,j+1)));
u_south = u_bottom + xq(iu(i,j));
u_east = (xq(iu(i,j)) + xq(iu(i+1,j)));
u_west = (u_left + xq(iu(i,j)));
v_north = (xq(iv(i-1,j+1)) + xq(iv(i,j+1)));
v_south = 2 * v_bottom;
Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);

%left row
i = 2;
for j = 2:ny-1
    u_north = (xq(iu(i,j)) + xq(iu(i,j+1)));
    u_south = (xq(iu(i,j-1)) + xq(iu(i,j)));
    u_east = (xq(iu(i,j)) + xq(iu(i+1,j)));
    u_west = (u_left + xq(iu(i,j)));
    v_north = (xq(iv(i-1,j+1)) + xq(iv(i,j+1)));
    v_south = (xq(iv(i-1,j)) + xq(iv(i,j)));
    Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);
end

%top left corner
i = 2;
j = ny;
u_north = u_top + xq(iu(i,j));
u_south = (xq(iu(i,j-1)) + xq(iu(i,j)));
u_east = (xq(iu(i,j)) + xq(iu(i+1,j)));
u_west = (u_left + xq(iu(i,j)));
v_north = 2 * v_top;
v_south = (xq(iv(i-1,j)) + xq(iv(i,j)));
Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);

%bottom row
j = 1;
for i = 3:nx-1
    u_north = (xq(iu(i,j)) + xq(iu(i,j+1)));
    u_south = u_bottom + xq(iu(i,j)); %CHECK THIS AGIAN TOMO
    u_east = (xq(iu(i,j)) + xq(iu(i+1,j)));
    u_west = (xq(iu(i-1,j)) + xq(iu(i,j)));
    v_north = (xq(iv(i-1,j+1)) + xq(iv(i,j+1)));
    v_south = 2 * v_bottom;
    Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);    
end

%bottom right corner
j = 1;
i = nx;
u_north = (xq(iu(i,j)) + xq(iu(i,j+1)));
u_south = u_bottom + xq(iu(i,j));
u_east = (u_right + xq(iu(i,j)));
u_west = (xq(iu(i-1,j)) + xq(iu(i,j)));
v_north = (xq(iv(i-1,j+1)) + xq(iv(i,j+1)));
v_south = 2 * v_bottom;
Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);  

%right row
i = nx;
for j = 2:ny - 1
    u_north = (xq(iu(i,j)) + xq(iu(i,j+1)));
    u_south = (xq(iu(i,j-1)) + xq(iu(i,j)));
    u_east = (u_right + xq(iu(i,j)));
    u_west = (xq(iu(i-1,j)) + xq(iu(i,j)));
    v_north = (xq(iv(i-1,j+1)) + xq(iv(i,j+1)));
    v_south = (xq(iv(i-1,j)) + xq(iv(i,j)));
    Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);
end

%top right corner
i = nx;
j = ny;
u_north = u_top + xq(iu(i,j));
u_south = (xq(iu(i,j-1)) + xq(iu(i,j)));
u_east = (u_right + xq(iu(i,j)));
u_west = (xq(iu(i-1,j)) + xq(iu(i,j)));
v_north = 2 * v_top;
v_south = (xq(iv(i-1,j)) + xq(iv(i,j)));
Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);


%top row
j = ny;
for i = 3:nx-1
    u_north = u_top + xq(iu(i,j));
    u_south = (xq(iu(i,j-1)) + xq(iu(i,j)));
    u_east = (xq(iu(i,j)) + xq(iu(i+1,j)));
    u_west = (xq(iu(i-1,j)) + xq(iu(i,j)));
    v_north = 2 * v_top;
    v_south = (xq(iv(i-1,j)) + xq(iv(i,j)));
    Aq(iu(i,j)) = (1 / (4 * dx)) * (-u_west^2 + u_east^2) + (1 / (4 * dy)) * (-v_south * u_south + v_north * u_north);
end

%====Y DIRECTION====
%interior pts
for i = 2:nx-1
   for j = 3:ny-1
       v_north = (xq(iv(i,j)) + xq(iv(i,j+1)) );
       v_south = (xq(iv(i,j-1)) + xq(iv(i,j)) );
       v_west = (xq(iv(i-1,j)) + xq(iv(i,j)));
       v_east = (xq(iv(i,j)) + xq(iv(i+1,j)));
       u_west = (xq(iu(i,j-1)) + xq(iu(i,j)) );
       u_east = (xq(iu(i+1,j-1)) + xq(iu(i+1,j)) );
       Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);
   end
end

%bottom left corner
i = 1;
j = 2;
v_north = (xq(iv(i,j)) + xq(iv(i,j+1)) );
v_south = (v_bottom + xq(iv(i,j)) );
v_west = 2 * v_left;
v_east = (xq(iv(i,j)) + xq(iv(i+1,j)));
u_west = 2 * u_left;
u_east = (xq(iu(i+1,j-1)) + xq(iu(i+1,j)) );
Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);    

%left row
i = 1;
for j = 3:ny-1
    v_north = (xq(iv(i,j)) + xq(iv(i,j+1)) );
    v_south = (xq(iv(i,j-1)) + xq(iv(i,j)) );
    v_west = 2 * v_left;
    v_east = (xq(iv(i,j)) + xq(iv(i+1,j)));
    u_west = 2 * u_left;
    u_east = (xq(iu(i+1,j-1)) + xq(iu(i+1,j)) );
    Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);    
end

%top left corner
i = 1;
j = ny;
v_north = (v_top + xq(iv(i,j)) );
v_south = (xq(iv(i,j-1)) + xq(iv(i,j)) );
v_west = 2 * v_left;
v_east = (xq(iv(i,j)) + xq(iv(i+1,j)));
u_west = 2 * u_left;
u_east = (xq(iu(i+1,j-1)) + xq(iu(i+1,j)) );
Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);    

%bottom row
j = 2;
for i = 2:nx-1
    v_north = (xq(iv(i,j)) + xq(iv(i,j+1)) );
    v_south = (v_bottom + xq(iv(i,j)) );
    v_west = (xq(iv(i-1,j)) + xq(iv(i,j)));
    v_east = (xq(iv(i,j)) + xq(iv(i+1,j)));
    u_west = (xq(iu(i,j-1)) + xq(iu(i,j)) );
    u_east = (xq(iu(i+1,j-1)) + xq(iu(i+1,j)) );
    Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);    
end

%bottom right corner
j = 2;
i = nx;
v_north = (xq(iv(i,j)) + xq(iv(i,j+1)) );
v_south = (v_bottom + xq(iv(i,j)) );
v_west = (xq(iv(i-1,j)) + xq(iv(i,j)));
v_east = 2 * v_right;
u_west = (xq(iu(i,j-1)) + xq(iu(i,j)) );
u_east = 2 * u_right;
Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);  

%right row
i = nx;
for j = 3:ny-1
    v_north = (xq(iv(i,j)) + xq(iv(i,j+1)) );
    v_south = (xq(iv(i,j-1)) + xq(iv(i,j)) );
    v_west = (xq(iv(i-1,j)) + xq(iv(i,j)));
    v_east = 2 * v_right;
    u_west = (xq(iu(i,j-1)) + xq(iu(i,j)) );
    u_east = 2 * u_right;
    Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);
end

%top right corner
i = nx;
j = ny;
v_north = (v_top + xq(iv(i,j)) );
v_south = (xq(iv(i,j-1)) + xq(iv(i,j)) );
v_west = (xq(iv(i-1,j)) + xq(iv(i,j)));
v_east = 2 * v_right;
u_west = (xq(iu(i,j-1)) + xq(iu(i,j)) );
u_east = 2 * u_right;
Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);

%top row
j = ny;
for i = 2:nx-1
    v_north = (v_top + xq(iv(i,j)) );
    v_south = (xq(iv(i,j-1)) + xq(iv(i,j)) );
    v_west = (xq(iv(i-1,j)) + xq(iv(i,j)));
    v_east = (xq(iv(i,j)) + xq(iv(i+1,j)));
    u_west = (xq(iu(i,j-1)) + xq(iu(i,j)) );
    u_east = (xq(iu(i+1,j-1)) + xq(iu(i+1,j)) );
    Aq(iv(i,j)) = (1 / (4 * dx)) * (- u_west * v_west + u_east * v_east ) + (1 / (4 * dy)) * (-v_south^2 + v_north^2);
end

end

%=====================================================
function define_BC()
%set any desired BCs here

global u_right v_right u_top v_top u_left v_left u_bottom v_bottom Re Lx nu

%left wall BC
u_right = 0;
v_right = 0;

%top wall BC
u_top = 1;
v_top = 0;

%right wall BC
u_left = 0;
v_left = 0;

%bottom wall BC
u_bottom = 0;
v_bottom = 0;

%Reynolds number and viscosity
Re = 1000;
nu = u_top * Lx / Re;

end

%=====================================================
function Ax = Atimes(x, step)
%This function computes A*x for use in the CG solver, depending on which
%step of the projection (fractional-step) method one is on.
%INPUT: x vector
%       step integer
%OUTPUT: Ax vector

global dt nu

if step == 1
   %first step
   Ax = x - (dt / 2) * nu * lap(x);
elseif step == 2
   %second step
   Ax = div(R_inv(grad(x)));
else
   error('"step" parameter is invalid (must be 1 or 2).');
end

end

%=====================================================
function R_inv_x = R_inv(x)
%computes R^{-1} to 2nd-order temporal accuracy
%INPUT: x vector
%OUTPUT: R_inv_x vector

global dt nu

R_inv_x = x + (dt / 2) * nu * lap(x);

end

%=====================================================
function Sx = Stimes(x)
%INPUT: x vector (in Ax = b)
%OUTPUT: Sx vector, which is S * x

global dt nu

Sx = x + (dt / 2) * nu * lap(x);

end

%=====================================================
function x = CG_solv(x0, b, eq)
%{
   %Description: Conjugate gradient method solver for Ax=b, primarily in
   uses for incompressible flow solvers where A is symmetric,
   positive-definite.
   %Inputs:
   % A matrix (symmetric, positive-definite, known)
   % b matrix (known)
   % x0 matrix (initial guess matrix)
   
   %Outputs:
   % x matrix (solved solution to Ax = b)
%}
   %Loop/Convergence Criteria
   %this number is high because the change in velocity at the beginning is
   %very large, which may require many iterations in the CG method solver
   %to produce the desired results.

   MAX_IT = 10000;

   if eq == 1
       %intermediate momentum equation
       tol = 1e-3;
   elseif eq == 2
       %pressure poisson equation
       tol = 1e-4;
   else
       %error
       error('Incorrect "step" parameter value: must be 1 or 2.')
   end

   %initialize loop count
   count = 1;

   %set x to be x0 as initial guess
   x = x0;

   %initialize the initial guess residual
   r = b - Atimes(x0, eq);
  
   %Store d_0 (which is d)
   d = r;

   %store the quantity r_i^T * r_i
   delta_new = r.' * r;
   delta_0 = delta_new;

   %calculate initial residual
   resid = delta_new;

   while (resid > (tol^2 * delta_0)) && (count < MAX_IT)
       %Calculate Ad_i
       q = Atimes(d, eq);

       %calculate alpha_i
       alpha = (delta_new) ./ (d.' * q);
       
       %Calculate x_i+1
       x = x + alpha * d;

       if (mod(count, 50) == 0)
           %Calculate r_i+1 (which now is stored as r = r_i+1)
           r = b - Atimes(x, eq);
       else         
           r = r - alpha * q;
       end

       %assign delta_old to be the delta_new just computed
       delta_old = delta_new;
       delta_new = r.' * r;

       %Calculate beta_i+1
       beta = (delta_new) / (delta_old);

       %update d_i+1 (which is d_i here since it loops around)
       d = r + beta * d;

       %update count
       count = count + 1;

       %calculate updated residual
       resid = delta_new;
   end

   %spit out count in command window
%     fprintf('Iteration count for Equation %d: n = %d with residual = %e\n', eq, count - 1, resid);
%     fprintf('Iteration count for Equation %d: n = %d\n', eq, count - 1);

end

%=====================================================
function [q,p,A] = define_IC()
%INPUTS: NONE
%OUTPUTS: q vector of size nq
%         p vector of size np
%         Aold vector
global nq np

q = zeros(nq,1);
p = zeros(np,1);
A = adv(q);

end


%=====================================================
function draw_results(q, p, rms_residual)
%draws the results onto contours and extrapolates to the wall.

global nx ny Re t_arr p_x p_y u_x u_y iu iv v_x

[u_center, v_center, ip_shift_ptr] = compute_center(q);

%need to unstack u and v
for i = 1:nx
    for j = 1:ny
        u_plot(i,j) = u_center(ip_shift_ptr(i,j));
        v_plot(i,j) = v_center(ip_shift_ptr(i,j));
    end
end

%need to unstack p
p = [0; p]; %set the first value to be the pinned value (which I set to be 
            % 0; can be any value since we only concern ourselves w the
            % gradient of p)

for i = 1:nx
    for j = 1:ny
        p_plot(i,j) = p(ip_shift_ptr(i,j));
    end
end

[omega] = compute_vorticity(u_plot, v_plot);

%================Velocity Contours================
figure;
contourf(p_x, p_y, u_plot,50);
xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
title(['$u$-Velocity Contours for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
set(gcf,'Position',[0 25 1200 600]);
axis equal;
colorbar;

figure;
contourf(p_x, p_y, v_plot,50);
xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
title(['$v$-Velocity Contours for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
set(gcf,'Position',[0 25 1200 600]);
axis equal;
colorbar;

%================Velocity Magnitude================
figure;
contourf(p_x, p_y, sqrt(u_plot.^2 + v_plot.^2),50);
xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
title(['Velocity Magnitude for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
colorbar;
set(gcf,'Position',[0 25 1200 600]);
axis equal;

%================Pressure Gradient================
figure;
contourf(p_x, p_y, p_plot,50);
xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
title(['Pressure Gradient for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
colorbar;
set(gcf,'Position',[0 25 1200 600]);
axis equal;

%================RMS Residual================
t_steps = 1:length(t_arr)-1;
figure;
semilogy(t_steps, rms_residual, 'LineWidth',2);
xlabel('Time Steps','FontSize', 16, 'Interpreter','latex');
ylabel('RMS Residual','FontSize', 16, 'Interpreter','latex');
title(['RMS Residual for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
set(gcf,'Position',[0 25 1200 600]);


%================Velocity Vectors================
figure;
quiver(p_x, p_y, u_plot, v_plot);
% hold on;
% startx = (0:0.1:1.0);
% starty = ones(size(startx));
% streamline(p_x, p_y, u_plot, v_plot, startx, starty);
xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
title(['Velocity Vectors for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
set(gcf,'Position',[0 25 1200 600]);



%================VALIDATION================
%==u components==
u_Re_400_ghia = [0; -0.08186; -0.09266; -0.10338; -0.14612; -0.24299; -0.32726; -0.17119; ...
                -0.11477; 0.02135; 0.16256; 0.29093; 0.55892; 0.61756; 0.68439; 0.75837; 1];
u_Re_1000_ghia = [0; -0.18109; -0.20196; -0.2222; -0.2973; -0.38289; -0.27805; -0.10648; ...
                -0.06080; 0.05702; 0.18719; 0.33304; 0.46604; 0.51117; 0.57492; 0.65928; 1];
Re_ghia_y_coord = (1 / 129) .* [0; 8; 9; 10; 14; 23; 37; 59; 65; 80; 95; 110; 123; 124; 125; 126; 129];


%compute u-comp. values from sim along vertical geometric center of cavity
for j = 1:ny
    u_gc(j) = q(iu(nx/2+1,j));
end


%==v components==
v_Re_400_ghia = [0; 0.1836; 0.19713; 0.2092; 0.22965; 0.28124; 0.30203; 0.30174; 0.05186; ...
                -0.38598; -0.44993; -0.23827; -0.22847; -0.19254; -0.15663; -0.12146; 0];
v_Re_1000_ghia = [0; 0.27485; 0.29012; 0.30353; 0.32627; 0.37095; 0.33075; 0.32235; 0.02526; ...
                -0.31966; -0.42665; -0.51550; -0.39188; -0.33714; -0.27669; -0.21388; 0];
Re_ghia_x_coord = (1 / 129) .* [0; 9; 10; 11; 13; 21; 30; 31; 65; 104; 111; 117; 122; 123; 124; 125; 129];

%compute v-comp. values from sim along vertical geometric center of cavity
for i = 1:nx
    v_gc(i) = q(iv(i,ny/2+1));
end


%==u-component comparison==
if Re == 400
    figure;
    hold on;
    scatter(u_Re_400_ghia, Re_ghia_y_coord, 50, 'filled');
    plot(u_gc, u_y(nx/2+1,:), '-b','LineWidth', 2);
    xlabel('$u_{\mathrm{gc}}$','FontSize', 16, 'Interpreter','latex');
    ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
    title(['$u$-velocity along Vertical Line through Geometric Center for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
    legend('Ghia \textit{et al.}', 'This Work', 'Interpreter', 'latex', 'Location','best','FontSize', 16);
    set(gcf,'Position',[0 25 1200 600]);

    figure;
    hold on;
    scatter(Re_ghia_x_coord, v_Re_400_ghia, 50, 'filled');
    plot(v_x(:,ny/2+1), v_gc, '-b','LineWidth', 2);
    xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
    ylabel('$v_{\mathrm{gc}}$','FontSize', 16, 'Interpreter','latex');
    title(['$v$-velocity along Horizontal Line through Geometric Center for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
    legend('Ghia \textit{et al.}', 'This Work', 'Interpreter', 'latex', 'Location','best','FontSize', 16);
    set(gcf,'Position',[0 25 1200 600]);

elseif Re == 1000
    figure;
    hold on;
    scatter(u_Re_1000_ghia, Re_ghia_y_coord, 50, 'filled');
    plot(u_gc, u_y(nx/2+1,:), '-b','LineWidth', 2);
    xlabel('$u_{\mathrm{gc}}$','FontSize', 16, 'Interpreter','latex');
    ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
    title(['$u$-velocity along Vertical Line through Geometric Center for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
    legend('Ghia \textit{et al.}', 'This Work', 'Interpreter', 'latex', 'Location','best','FontSize', 16);
    set(gcf,'Position',[0 25 1200 600]);

    figure;
    hold on;
    scatter(Re_ghia_x_coord, v_Re_1000_ghia, 50, 'filled');
    plot(v_x(:,ny/2+1), v_gc, '-b','LineWidth', 2);
    xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
    ylabel('$v_{\mathrm{gc}}$','FontSize', 16, 'Interpreter','latex');
    title(['$v$-velocity along Horizontal Line through Geometric Center for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
    legend('Ghia \textit{et al.}', 'This Work', 'Interpreter', 'latex', 'Location','best','FontSize', 16);
    set(gcf,'Position',[0 25 1200 600]);

end

end


%=====================================================
function [u_center, v_center, ip_shift_ptr] = compute_center(q)
%this function computes the quantities at the cell center via
%interpolation/averaging.
%INPUT: q vector
%OUTPUT: u_center vector containing averaged values of u at cell centers
%        v_center vector containing averaged values of v at cell centers
%        ip_shift_ptr containing a shifted pressure pointer to start at 1
%           for pinned value.

global nx ny np iu iv ip u_left u_right v_top v_bottom

u_center = zeros(np+1,1);
v_center = zeros(np+1,1);

ip_shift_ptr = ip + 1;

%==========u velocity, cell-center==========
%interior nodes
%USE iu
for i = 2:nx-1
    for j = 1:ny-1
        u_center(ip_shift_ptr(i,j)) = 0.5 * (q(iu(i+1,j)) + q(iu(i,j)));
    end
end

%left row
i = 1;
for j = 1:ny
    u_center(ip_shift_ptr(i,j)) = 0.5 * (q(iu(i+1,j)) + u_left);
end

%top row
j = ny;
for i = 2:nx-1
    %index from 2 to nx-1 because the left and right row already encompass
    %the corners
    u_center(ip_shift_ptr(i,j)) = 0.5 * (q(iu(i+1,j)) + q(iu(i,j)));
end

%right row
i = nx;
for j = 1:ny
    u_center(ip_shift_ptr(i,j)) = 0.5 * (q(iu(i,j)) + u_right);
end

%bottom row
j = 1;
for i = 2:nx-1
    u_center(ip_shift_ptr(i,j)) = 0.5 * (q(iu(i+1,j)) + q(iu(i,j)));
end

%==========v velocity, cell-center==========
%interior nodes
%USE iv
for j = 2:ny-1
    for i = 2:nx-1
        v_center(ip_shift_ptr(i,j)) = 0.5 * (q(iv(i,j)) + q(iv(i,j+1)));
    end
end

%left row
i = 1;
for j = 2:ny-1
    %go to 2:ny-1 because the top and bottom rows take care of the corners.
    v_center(ip_shift_ptr(i,j)) = 0.5 * (q(iv(i,j)) + q(iv(i,j+1)));
end

%bottom row
j = 1;
for i = 1:nx
    v_center(ip_shift_ptr(i,j)) = 0.5 * (v_bottom + q(iv(i,j+1)));
end

%top row
j = ny;
for i = 1:nx
    v_center(ip_shift_ptr(i,j)) = 0.5 * (v_top + q(iv(i,j)));
end

%right row
i = nx;
for j = 2:ny-1
    %go to 2:ny-1 because the top and bottom rows take care of the corners.
    v_center(ip_shift_ptr(i,j)) = 0.5 * (q(iv(i,j)) + q(iv(i,j+1)));
end

end


%=====================================================
function [omega] = compute_vorticity(u_vel, v_vel)
%this function computes the discrete vorticity using forward differences
%INPUT: q vector
%OUTPUT: omega vector containing vorticity at cell centers

global nx ny dx dy p_x p_y Re
 
omega = zeros((nx-1),(ny-1));

for i = 1:nx-1
    for j = 1:ny-1
        omega(i,j) = (v_vel(i+1,j) - v_vel(i,j)) / dx - (u_vel(i,j+1) - u_vel(i,j)) / dy;
    end
end

%=====Vorticity Contours=====
figure;
contourf(p_x(1:nx-1,1:ny-1), p_y(1:nx-1,1:ny-1), omega,50);
xlabel('$x/L_x$','FontSize', 16, 'Interpreter','latex');
ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
title(['Vorticity Contours for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
colorbar;
set(gcf,'Position',[0 25 1200 600]);


%=====Validation=====
omega_ghia_Re_400 = [53.6863; 34.6351; 26.5825; 21.0985; 16.89; 13.704; 11.4537; 10.0545; 9.38889; 9.34599; 9.88979; 11.2018; 13.9068; 19.6859; 35.0773];
omega_ghia_Re_1000 = [75.598; 51.0557; 40.5437; 32.2953; 25.4341; 20.2666; 16.835; 14.8901; 14.0928; 14.1374; 14.8061; 16.0458; 18.312; 23.8707; 42.1124];
x_ghia_omega = .0625 * [1; 2; 3; 4; 5; 6; 7; 8; 9; 10; 11; 12; 13; 14; 15];

if Re == 400
    figure;
    hold on;
    scatter(x_ghia_omega, omega_ghia_Re_400, 50, 'filled');
    plot(p_x(1:nx-1,end), omega(nx-1,:), '-b','LineWidth', 2);
    xlabel('$u_{\mathrm{gc}}$','FontSize', 16, 'Interpreter','latex');
    ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
    title(['Vorticity along Moving Boundary for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
    legend('Ghia \textit{et al.}', 'This Work', 'Interpreter', 'latex', 'Location','best','FontSize', 16);
    set(gcf,'Position',[0 25 1200 600]);
elseif Re == 1000
    figure;
    hold on;
    scatter(x_ghia_omega, omega_ghia_Re_1000, 50, 'filled');
    plot(p_x(1:nx-1,end), omega(:,ny-1), '-b','LineWidth', 2);
    xlabel('$u_{\mathrm{gc}}$','FontSize', 16, 'Interpreter','latex');
    ylabel('$y/L_y$','FontSize', 16, 'Interpreter','latex');
    title(['Vorticity along Moving Boundary for $\mathrm{Re}=$ ', num2str(Re)],'FontSize', 16,'Interpreter','latex');
    legend('Ghia \textit{et al.}', 'This Work', 'Interpreter', 'latex', 'Location','best','FontSize', 16);
    set(gcf,'Position',[0 25 1200 600]);  
end

end