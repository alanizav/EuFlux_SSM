import euflux_ssm


def test_public_names_exist():
    for name in euflux_ssm.__all__:
        assert hasattr(euflux_ssm, name), name


def test_net_flow_alias():
    assert euflux_ssm.net_flow is euflux_ssm.net_flux
