from pde_pricer.scheme.adi import ADIScheme


class CraigSneydScheme(ADIScheme):
    """ADI, then a correction for the cross term. Relies on theta = 0.5.
    
    TODO: Look into other thetas.
    """

    def correct(self, known, target, operator, dt, explicit_results):
        """Repeat sweeps from the explicit step's results, with the cross term averaged between old and new.

        explicit_results + 1/2 dt (mixed(Douglas) - mixed(known))
        """
        period = (target.time, known.time)
        change = operator.explicit_mixed(target, period) - operator.explicit_mixed(known, period)
        target.values[target.interior] = (explicit_results + 0.5 * dt * change)[target.interior]
        self.implicit(known, target, operator, dt)
