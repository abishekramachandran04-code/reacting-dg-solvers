// Preserve individual DG traces and conservative coefficients, without averaging
// primitives across cell faces. Postprocessing evaluates the polynomial itself.
std::ofstream out("soln/nodes_"+std::to_string(iter)+"_"+std::to_string(rank)+".csv");
if(!out) throw std::runtime_error("Cannot write reference nodes");
out<<std::setprecision(17)<<"cell,node,x,rho,rhou,rhoE,T,p";
for(unsigned int k=0;k<ns;++k) out<<",rhoY_"<<gas->speciesName(k);
out<<'\n';
std::vector<types::global_dof_index> indices(fe->dofs_per_cell);
for(const auto &cell:dof_handler.active_cell_iterators()) {
  cell->get_dof_indices(indices);
  for(unsigned int node=0;node<indices.size();++node) {
    const auto i=indices[node];
    out<<rank*n_cells+cell->active_cell_index()<<','<<node<<','<<x(i)
       <<','<<state[0](i)<<','<<state[1](i)<<','<<state[2](i)
       <<','<<temperature(i)<<','<<pressure(i);
    for(unsigned int k=0;k<ns;++k) out<<','<<state[k+3](i);
    out<<'\n';
  }
}
if(!out) throw std::runtime_error("Failed writing reference nodes");
if(rank==0) std::cout<<"REFERENCE SNAPSHOT "<<iter<<std::endl;
