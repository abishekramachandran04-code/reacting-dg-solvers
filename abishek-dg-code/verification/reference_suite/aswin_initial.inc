// Problem-data adapter only. The supplied Aswin numerical methods are retained.
std::ifstream input("initial_nodes.dat");
std::string magic;
unsigned int cells_in, degree_in, species_in;
double length_in;
if(!(input>>magic>>cells_in>>degree_in>>species_in>>length_in) ||
   magic!="reference_nodes_v1" || cells_in!=n_cells*nprocs ||
   degree_in!=dg_degree || species_in!=ns ||
   std::abs(length_in-length_global)>1e-12*length_global)
  throw std::runtime_error("Incompatible reference initial-node file");
for(unsigned int k=0;k<ns;++k) {
  std::string name; input>>name;
  if(name!=gas->speciesName(k)) throw std::runtime_error("Initial species ordering differs");
}
std::vector<double> inlet_Y(ns);
input>>density_in>>velocity_in>>temperature_in>>pressure_out;
for(auto &v:inlet_Y) input>>v;
gas->setMassFractions(inlet_Y.data());
gas->setState_TD(temperature_in,density_in);
molefrac_in.resize(ns); gas->getMoleFractions(molefrac_in.data());
flame_speed=velocity_in;
std::vector<std::vector<types::global_dof_index>> indices(n_cells);
for(const auto &cell:dof_handler.active_cell_iterators()) {
  indices[cell->active_cell_index()].resize(fe->dofs_per_cell);
  cell->get_dof_indices(indices[cell->active_cell_index()]);
}
for(unsigned int cell=0;cell<cells_in;++cell)
  for(unsigned int node=0;node<=dg_degree;++node) {
    unsigned int given_cell,given_node;
    input>>given_cell>>given_node;
    if(!input || given_cell!=cell || given_node!=node)
      throw std::runtime_error("Unordered reference nodes");
    for(unsigned int eq=0;eq<neq;++eq) {
      double value; input>>value;
      if(!input || !std::isfinite(value)) throw std::runtime_error("Invalid initial state");
      if(cell>=rank*n_cells && cell<(rank+1)*n_cells)
        state[eq](indices[cell-rank*n_cells][node])=value;
    }
  }
std::string extra;
if(input>>extra) throw std::runtime_error("Unexpected trailing initial data");
