#include "TestSupport.h"
#include <iostream>
#include <utility>
int main(int argc, char **argv)
{
  using namespace reactive;
  parallel::Session session(argc, argv);
  try
  {
    if (argc < 2 || argc > 3)
      throw std::runtime_error("Expected mechanism path and optional test name");
    Mechanism m;
    parallel::collective([&] { m.load(argv[1]); });
    const std::pair<const char *, void (*)(const Mechanism &)> cases[] = {
        {"physics", tests::physics},
        {"cantera", tests::cantera},
        {"transport", tests::transport},
        {"mass", tests::mass},
        {"positivity", tests::positivity},
        {"ching_positivity", tests::ching_positivity},
        {"archived_nonreacting_cell", tests::archived_nonreacting_cell},
        {"dg_transport", tests::dg_transport},
        {"chemistry", tests::chemistry},
        {"implicit", tests::implicit},
        {"integrators", tests::integrators},
        {"mpi", tests::mpi},
        {"dimensional_reduction", tests::dimensional_reduction},
        {"taylor_green", tests::taylor_green},
        {"gradient_options", tests::gradient_options},
        {"overintegration", tests::overintegration},
        {"lifted_diagnostics", tests::lifted_diagnostics}};
    bool ran = false;
    for (const auto &test : cases)
      if (argc == 2 || argv[2] == std::string(test.first))
      {
        std::cout << "Running " << test.first << std::endl;
        test.second(m);
        std::cout << "PASS " << test.first << std::endl;
        ran = true;
      }
    if (!ran)
      throw std::runtime_error("Unknown test name");
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
